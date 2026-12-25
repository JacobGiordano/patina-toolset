"""cast_concrete and water_stains: real holes, a calm skin, runs that end raggedly and cover as much as asked for."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from patina.tex.reference import cast_concrete as C, water_stains as S

N = 256
CAST = dict(size=0.03, holes=0.5, patchy=0.5, tie_size=0.06, ties=((0.5, 0.5),), repeat=(2, 2), joints=1, joint_at=0.5, crumbled=0.4, sandy=0.4, rough=0.5, uneven=0.5, cloudy=0.4, seed=1)
STAIN = dict(length=0.35, strength=0.7, width=0.055, streaky=0.5, uneven=0.5, grain=0.5, speck=0.02, wander=0.3, seed=3)


def cast(inputs=None, **kw):
    p = {**CAST, **kw}
    return C.cast_concrete(SimpleNamespace(size=(N, N), seed=np.uint32(1)), inputs or {}, {**p, "size": p["size"] * N, "tie_size": p["tie_size"] * N})


def stains(inputs=None, n=N, **kw):
    p = {**STAIN, **kw}
    return S.water_stains(SimpleNamespace(size=(n, n), seed=np.uint32(1)), inputs or {}, {**p, **{k: p[k] * n for k in ("length", "width", "speck")}})


def test_tie_holes_are_where_the_list_says():
    c = cast(ties=((0.25, 0.3), (0.75, 0.8)), repeat=(1, 1))
    y, x = np.nonzero(c["ties"] > 0.5)
    for px, py in ((0.25, 0.3), (0.75, 0.8)):
        near = np.hypot(x / N - px, y / N - py) < 0.05
        assert abs(x[near].mean() / N - px) < 0.01 and abs(y[near].mean() / N - py) < 0.01
        assert np.median(c["height"][int(py * N), int(px * N)]) < -0.8            # deep, in units of size
    assert (np.minimum(np.hypot(x / N - 0.25, y / N - 0.3), np.hypot(x / N - 0.75, y / N - 0.8)) < 0.05).all()
    assert (cast(tie_size=0.0)["ties"] == 0).all()


def test_more_holes_and_where_density_says():
    plain = dict(tie_size=0.0, joints=0, patchy=0.0)
    few, many = (np.mean(cast(holes=v, **plain)["holes"] > 0.2) for v in (0.2, 1.0))
    assert 0 < few < 0.5 * many and cast(holes=0.0, **plain)["holes"].max() == 0
    left = np.zeros((N, N), np.float32)
    left[:, :N // 2] = 1.0
    h = cast({"density": left}, holes=1.0, **plain)["holes"] > 0.2
    assert h[:, :N // 2 - 8].mean() > 0.01 and h[:, N // 2 + 8:-8].mean() == 0


def test_the_joint_lies_at_its_height_and_breaks_where_told():
    broken = np.zeros((N, N), np.float32)
    broken[:, 40:90] = 1.0
    c = cast({"broken": broken}, holes=0.0, tie_size=0.0, joint_at=0.25)
    rows = c["holes"].mean(axis=1)
    assert abs(int(np.argmax(rows)) / N - 0.25) < 0.02 and rows[N // 2:].max() < 0.01
    assert c["holes"][56:72, 45:85].mean() > 4 * c["holes"][56:72, 120:240].mean()
    assert cast(joints=0, holes=0.0, tie_size=0.0)["holes"].max() == 0


def test_the_skin_stays_calm():
    """Clouds of one size over the whole wall are what the best script was criticised for (0.066 in this measure). Here 0.026 to 0.028 over
    five seeds, 0.012 without clouds, 0.058 to 0.067 with cloudy=1."""
    def patches(**kw):
        t = cast(size=0.0075, holes=0.0, tie_size=0.0, joints=0, **kw)["tone"]
        assert abs(t.mean() - 0.5) < 0.03
        return t.reshape(16, 16, 16, 16).mean((1, 3)).std()

    assert patches(cloudy=0.0) < 0.016 < patches() < 0.035 < patches(cloudy=1.0)


@pytest.mark.parametrize("kw", ({}, dict(streaky=1.0), dict(grain=0.0), dict(grain=1.0), dict(uneven=1.0)))
def test_the_stain_covers_what_the_table_asks_for(kw):
    for want in (0.1, 0.3, 0.5, 0.8):
        got = stains({"amount": np.full((N, N), want, np.float32)}, **kw)["out"].mean()
        assert abs(got - want) < 0.075, (want, got)
    assert stains({"amount": np.zeros((N, N), np.float32)}, **kw)["out"].max() < 1e-3


def test_runs_start_dark_at_the_top_and_end_at_different_heights():
    w = stains(strength=0.9, uneven=0.7)
    rows = w["out"].mean(axis=1)
    assert rows[:16].mean() > 0.7 and rows[16:48].mean() > rows[64:96].mean() > rows[128:160].mean()
    ends = np.array([np.max(np.nonzero(c > 0)[0], initial=0) for c in w["wet"].T]) / N
    assert ends.std() > 0.08 and ends.max() > 1.6 * np.median(ends)


def test_a_source_runs_down_and_nowhere_else():
    src = np.zeros((N, N), np.float32)
    src[200:206, 100:140] = 1.0                                                   # runs on over the border of the tile
    w = stains({"source": src}, length=0.5, wander=0.0)
    on = w["wet"] > 0
    cols = np.nonzero(on.any(axis=0))[0]
    assert cols.min() >= 98 and cols.max() <= 141 and not on[190:198].any()
    assert on[250:, 105:135].mean() > 0.6 and on[:6, 105:135].mean() > 0.6        # below the source, and in the next tile at its top
    line, dot = np.zeros((N, N), np.float32), np.zeros((N, N), np.float32)
    line[50:52, 40:200], dot[50:52, 118:122] = 1.0, 1.0
    a, b = (stains({"source": q}, wander=0.0, uneven=0.0, width=0.2)["wet"][60, 120] for q in (line, dot))
    assert b < a                                                                  # less water from a narrow source


def test_dirt_settles_in_the_pores():
    t = np.full((N, N), 0.5, np.float32)
    t[::8] = 0.2
    w = stains({"surface": t, "amount": np.full((N, N), 0.4, np.float32)})["out"]
    assert w[::8].mean() > w[4::8].mean() + 0.1


@pytest.mark.parametrize("axis", (0, 1))
def test_no_seam(axis):
    c = cast(joint_at=0.3)
    src = np.zeros((N, N), np.float32)
    src[100:103] = 1.0
    w = stains({"source": src}, length=1.0)
    for f in (c["height"], c["tone"], c["sand"]) + ((w["out"],) if axis == 0 else (w["out"], stains()["out"])):
        step = np.abs(f - np.roll(f, 1, axis)).mean(axis=1 - axis)
        assert step[0] < 1.8 * np.median(step) + 1e-6
