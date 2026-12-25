"""aggregate: what the generated node checks cannot see: whole stones, stones that fit, holes, open cracks."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from patina.tex.reference import aggregate as A

BASE = dict(size=0.09, smallest=0.03, amount=1.0, large=0.5, proud=0.4, angular=1.0, rough=0.5, depth=1.0, seed=3)


def bed(n=256, inputs=None, **kw):
    p = {**BASE, **kw}
    return A.aggregate(SimpleNamespace(size=(n, n), seed=np.uint32(1)), inputs or {}, {**p, "size": p["size"] * n, "smallest": p["smallest"] * n})


def flat(v, n=256):
    return np.full((n, n), v, np.float32)


def test_every_size_from_large_to_small_and_the_same_stones_at_every_resolution():
    levels = A.sizes(0.01, 0.0025, 0.9, 0.5, 2048)
    r = [x["radius"] for x in levels]
    assert r == sorted(r, reverse=True) and r[0] == pytest.approx(0.005 * 2048) and r[-1] == pytest.approx(0.00125 * 2048)
    assert all(a["first"] + a["cells"] ** 2 == b["first"] for a, b in zip(levels, levels[1:]))        # no number twice
    coarse = A.sizes(0.01, 0.0025, 0.9, 0.5, 256)
    assert len(coarse) < len(levels) and [x["first"] for x in coarse] == [x["first"] for x in levels[:len(coarse)]]


def test_small_stones_fill_the_room_the_large_ones_leave():
    few, many = bed(smallest=0.09, large=1.0, proud=0.0), bed(proud=0.0)
    assert few["stone"].mean() + 0.1 < many["stone"].mean() < 0.95
    areas = np.sort(np.unique(many["id"][many["id"] > 0], return_counts=True)[1])
    assert areas[-5:].mean() > 5 * np.median(areas)                             # a mixture, not one size


@pytest.mark.parametrize("share", [0.2, 0.5])
def test_gone_takes_whole_stones_and_that_share_of_them(share):
    full, part = bed(proud=0.0, depth=0.0), bed(inputs={"gone": flat(share)}, proud=0.0, depth=0.0)
    names, before = np.unique(full["id"], return_counts=True)
    left = dict(zip(*np.unique(part["id"], return_counts=True)))
    kept = np.array([left.get(i, 0) / c for i, c in zip(names[1:], before[1:]) if c > 40])
    assert np.mean((kept < 0.02) | (kept > 0.9)) > 0.98                          # all of a stone or nothing of it
    assert np.mean(kept < 0.5) == pytest.approx(share, abs=0.12)


def test_a_field_with_a_border_cuts_no_stone():
    half = flat(0.0)
    half[:, 128:] = 1.0
    full, part = bed(proud=0.0), bed(inputs={"gone": half}, proud=0.0)
    lost = [np.mean(part["id"][full["id"] == i] == i) for i in np.unique(full["id"][:, 120:136])[1:]]
    assert len(lost) > 12 and np.mean([(x < 0.1) or (x > 0.6) for x in lost]) > 0.85


def test_gone_one_is_an_open_crack():
    a = bed(inputs={"gone": flat(1.0)})
    assert a["id"].max() == 0 and a["stone"].max() < 0.02 and a["hole"].min() >= 0.45 and a["height"].max() < 0.6
    assert bed()["hole"].max() == 0 and bed(inputs={"gone": flat(0.0)})["hole"].max() == 0
    one = bed(inputs={"gone": flat(0.2)})["hole"]
    assert 0.05 < (one > 0.1).mean() < 0.3 and 0.5 < one.max() <= 0.66                 # single stones out: shallower than a crack


def test_ground_flush_or_standing_out():
    def relief(**kw):
        h = bed(**kw)["height"]
        return np.percentile(h, 95) - np.percentile(h, 5)

    assert relief(proud=0.0, rough=0.0) < 0.05 and relief(proud=1.0) > 3 * relief(proud=0.2)
    side = flat(0.0)
    side[:, 128:] = 1.0
    h = bed(inputs={"expose": side}, proud=0.8)["height"]
    assert h[:, 160:220].std() > 2 * h[:, 30:100].std()


def test_stones_lean_each_its_own_way():
    a = bed(n=512, proud=1.0, rough=0.0)
    gx = np.diff(a["height"], axis=1)[:, :]
    slopes = [np.median(gx[(a["id"][:, 1:] == i) & (a["id"][:, :-1] == i)]) for i in np.unique(a["id"])[1:] if (a["id"] == i).sum() > 400]
    assert len(slopes) > 15 and np.min(slopes) < 0 < np.max(slopes) and np.std(slopes) > 3e-4


def test_larger_stones_look_the_same_at_another_resolution():
    a, b = (bed(n=n, size=0.1, smallest=0.05) for n in (256, 1024))
    small = b["stone"].reshape(256, 4, 256, 4).mean((1, 3))
    assert np.abs(small - a["stone"]).mean() < 0.035 and abs(b["stone"].mean() - a["stone"].mean()) < 0.01
