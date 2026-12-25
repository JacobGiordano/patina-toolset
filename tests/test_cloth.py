"""folded and sewn_seam: a sheet that was folded up, cloth sewn together."""

import numpy as np
import pytest

from patina.tex.reference import folded as F
from tests.test_wear_kit import border_rank, ev, run  # noqa: F401  (ev is a fixture)

FLAT = dict(fold=0.0, rumple=0.0, crumple=0.0)


@pytest.mark.parametrize("params", [{}, dict(count=(3, 2), fold=1.0), dict(count=(9, 7), crumple=1.0, rumple=0.9, seed=4), dict(count=(6, 7), uneven=1.0, stiff=0.0, seed=2)])
def test_a_folded_sheet_runs_on_over_the_border(ev, params):  # noqa: F811
    out = run(ev, "folded", **params)
    for name in ("height", "crease"):
        for axis in (0, 1):
            assert border_rank(out[name], axis) > 0.01, (name, axis)


def test_nothing_done_to_the_sheet_leaves_it_flat(ev):  # noqa: F811
    out = run(ev, "folded", **FLAT)
    assert np.abs(out["height"] - 0.5).max() < 0.02 and out["crease"].max() < 0.01


def test_first_folds_go_across_the_tile_ridge_and_furrow_in_turn(ev):  # noqa: F811
    rows = 4
    h = run(ev, "folded", count=(4, rows), **{**FLAT, "fold": 0.6}, uneven=0.0)["height"]
    px = h.shape[0]
    at, off = [(2 * j + 1) * px // (2 * rows) for j in range(rows)], px // (6 * rows)
    line = h.mean(1)
    bend = [2 * line[y] - line[y - off] - line[(y + off) % px] for y in at]                              # > 0: a ridge
    assert all(a * b < 0 for a, b in zip(bend, bend[1:])) and min(map(abs, bend)) > 0.01


def test_crumples_come_from_crumple_and_loose_cloth_from_rumple(ev):  # noqa: F811
    rough = lambda **kw: np.abs(np.diff(run(ev, "folded", **{**FLAT, **kw}, seed=3)["height"], 2, axis=1)).mean()        # noqa: E731
    flat, half, full = (rough(crumple=c) for c in (0.0, 0.5, 1.0))
    assert flat < 0.2 * half and half < 0.7 * full
    tall = [run(ev, "folded", **{**FLAT, "rumple": r}, seed=3)["height"].std() for r in (0.0, 0.5, 1.0)]
    assert tall[0] < 0.1 * tall[1] and tall[1] < tall[2]


def test_the_height_is_not_cut_off(ev):  # noqa: F811
    for seed in range(3):
        h = run(ev, "folded", fold=1.0, rumple=1.0, crumple=1.0, seed=seed)["height"]
        assert (h <= 0).mean() + (h >= 1).mean() < 1e-3


def test_a_later_fold_ends_at_the_first_fold_without_a_cliff(monkeypatch):
    from patina.core.registry import get_registry
    from patina.testing import properties as P
    d = get_registry().lookup("folded")
    p = d.kernel_values(d.full_params(dict(count=(6, 7), fold=0.6, crumple=0.0, uneven=0.6, seed=2)), P._ctx((1024, 1024)))
    step = lambda: np.abs(np.diff(F.folded(P._ctx((1024, 1024)), {}, p)["height"], 2, axis=0)).max()      # noqa: E731
    soft = step()
    monkeypatch.setattr(F, "smooth", lambda lo, hi, x: np.ones_like(x))                                  # as it was: the tips cut off dead
    assert soft < 0.7 * step()


# --- sewn_seam


def runs(row):
    """How often a closed line of texels goes from below to above a half."""
    on = row > 0.5
    return int((on & ~np.roll(on, 1)).sum())


SEAM = dict(rough=0.0, pucker=0.0, width=0.1, thread=0.012)


def test_as_many_stitches_as_fit_and_all_rows(ev):  # noqa: F811
    t = run(ev, "sewn_seam", kind="felled", rows=3, stitch=0.05, **SEAM)["thread"]
    n = t.shape[0]
    lines = np.nonzero(t.max(1) > 0.5)[0]
    groups = np.split(lines, np.nonzero(np.diff(lines) > 1)[0] + 1)
    assert len(groups) == 3 and all(runs(t[g].max(0)) == 20 for g in groups)
    assert abs(np.mean(lines) / n - 0.5) < 0.01


@pytest.mark.parametrize("kind", ["lap", "felled", "piping", "butt"])
def test_seams_lie_where_they_were_put(ev, kind):  # noqa: F811
    out = run(ev, "sewn_seam", kind=kind, count=2, at=0.2, rows=0, **SEAM)
    n = out["height"].shape[0]
    bent = np.nonzero(np.abs(out["height"].mean(1) - 0.4) > 0.02)[0] / n
    assert out["thread"].max() == 0 and out["line"].max() > 0.5
    assert np.abs((bent - 0.2 + 0.25) % 0.5 - 0.25).max() < 0.12                                          # near 0.2 and 0.7 only
    assert (out["band"].max() > 0.9) == (kind != "butt")


def test_the_upper_cloth_lies_on_the_lower_one(ev):  # noqa: F811
    h = run(ev, "sewn_seam", kind="lap", rows=0, **SEAM)["height"].mean(1)
    n = len(h)
    rise, fall = np.argmax(np.diff(h)), np.argmin(np.diff(h))
    assert abs(fall / n - 0.55) < 0.01 and rise < fall and h[int(0.53 * n)] > 0.7
    assert h[int(0.2 * n)] == pytest.approx(0.4, abs=1e-4) and h[int(0.8 * n)] == pytest.approx(0.4, abs=1e-4)


def test_every_cloth_between_two_seams_has_its_id(ev):  # noqa: F811
    i = run(ev, "sewn_seam", count=3, at=0.0, kind="butt", **SEAM)["id"]
    n = i.shape[0]
    assert set(np.unique(i)) == {1, 2, 3} and len({int(i[int(y * n), n // 2]) for y in (0.17, 0.5, 0.83)}) == 3
    assert i[2, 0] == i[int(0.3 * n), 0] and i[-3, 0] == i[int(0.7 * n), 0]


def test_worn_seams_lose_stitches_and_keep_the_holes(ev):  # noqa: F811
    new, old = (run(ev, "sewn_seam", kind="butt", rows=2, stitch=0.04, worn=w, **SEAM) for w in (0.0, 0.6))
    assert 0.2 < old["thread"].sum() / new["thread"].sum() < 0.9
    lost = (new["thread"] > 0.5) & (old["thread"] < 0.1)
    assert lost.any() and old["line"].sum() > new["line"].sum()
    same = (old["thread"] > 0.5) & (new["thread"] > 0.5)
    assert same.sum() > 0.95 * (old["thread"] > 0.5).sum()                                               # the others stay where they were


def test_a_seam_down_is_the_same_seam_turned(ev):  # noqa: F811
    a, b = (run(ev, "sewn_seam", direction=d, at=0.4, count=2, seed=5) for d in ("across", "down"))
    for name in ("height", "thread", "line", "id"):
        assert np.array_equal(a[name], b[name].T), name


@pytest.mark.parametrize("params", [{}, dict(kind="felled", rough=1.0, seed=2), dict(kind="piping", count=4, pucker=1.0), dict(kind="butt", rough=1.0, worn=0.4, at=0.3),
                                    dict(direction="down", count=2, at=0.5)])
def test_a_seam_runs_on_over_the_border(ev, params):  # noqa: F811
    out = run(ev, "sewn_seam", **params)
    for name in ("height", "thread", "band", "line"):
        for axis in (0, 1) if out[name].any() else ():                                                   # butt has no band
            assert border_rank(out[name], axis) > 0.003, (name, axis)


def test_a_seam_on_the_border_is_whole(ev):  # noqa: F811
    a, b = (run(ev, "sewn_seam", at=at, rough=1.0, seed=2) for at in (0.0, 0.5))
    for name in ("height", "thread", "band", "line"):
        assert np.abs(np.roll(a[name], a[name].shape[0] // 2, 0) - b[name]).max() < 1e-3, name
