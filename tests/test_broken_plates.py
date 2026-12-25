"""broken_plates: broken plates that lie over each other. What the generated node tests cannot say: border over many seeds, tilt, hollows, no dots."""

import numpy as np
import pytest

from patina.tex.reference.broken_plates import sizes
from tests.test_wear_kit import border_rank, ev, run  # noqa: F401  (ev is a fixture)


@pytest.mark.parametrize("params", [{}, dict(size=0.35, stretch=6), dict(tilt=0, stray=1, stretch=1, size=0.1)])
def test_it_runs_on_over_the_border(ev, params):  # noqa: F811
    """One long ledge may lie along the border, so single tiles say little: over many seeds the border is a line like any other."""
    ranks = {}
    for seed in range(12):
        out = run(ev, "broken_plates", px=256, seed=seed, **params)
        for name in ("height", "lip", "scar"):
            for axis in (0, 1):
                ranks.setdefault((name, axis), []).append(border_rank(out[name], axis))
    assert min(np.mean(v) for v in ranks.values()) > 0.2, {k: round(np.mean(v), 2) for k, v in ranks.items()}


def slopes(h, axis):
    d = np.roll(h, -1, axis) - np.roll(h, 1, axis)
    return d.astype(np.float64)


def test_plates_rise_slowly_and_break_off_on_the_side_that_was_asked_for(ev):  # noqa: F811
    base = dict(stray=0.0, scars=0.0, worn=0.0, ragged=0.2, amount=1.0)
    down = slopes(run(ev, "broken_plates", angle=270, **base)["height"], 0)                  # image rows run down
    right = slopes(run(ev, "broken_plates", angle=0, **base)["height"], 1)
    even = slopes(run(ev, "broken_plates", angle=270, **{**base, "tilt": 0.0, "stray": 1.0})["height"], 0)

    def skew(d):
        return float((d ** 3).mean() / (d ** 2).mean() ** 1.5)

    assert skew(down) < -2 and skew(right) < -2 and abs(skew(even)) < 1.5             # saw teeth one way; as many edges up as down


def test_hollows_go_no_deeper_than_the_plate_and_only_where_asked(ev):  # noqa: F811
    none, all_ = (run(ev, "broken_plates", scars=s, amount=1.0) for s in (0.0, 1.0))
    assert none["scar"].max() == 0 and 0.3 < all_["scar"].mean() < 0.95
    assert all_["height"].min() >= 0 and all_["height"].mean() < none["height"].mean()


def test_more_small_ones_cover_more_and_none_leave_the_large_plates_alone(ev):  # noqa: F811
    ids = [len(np.unique(run(ev, "broken_plates", small=s, amount=1.0)["id"])) for s in (0.0, 0.5, 1.0)]
    assert ids[0] < ids[1] < ids[2]
    assert len(np.unique(run(ev, "broken_plates", size=0.3, smallest=0.3, amount=1.0)["id"])) < 20


def test_no_step_of_a_single_texel_dots_a_border(ev):  # noqa: F811
    """A plate that ends on another one thins out there: no lone texels that stand up from their surroundings."""
    h = run(ev, "broken_plates", px=1024, size=0.35, smallest=0.008, stretch=2, stray=1, tilt=0.5, amount=1, small=0.4, ragged=0.4, worn=0.05, scars=0.45, seed=8)["height"]
    around = np.stack([np.roll(h, s, a) for s in (-1, 1) for a in (0, 1)])
    lone = np.minimum(np.abs(h - around.max(0)), np.abs(h - around.min(0))) * ((h > around.max(0)) | (h < around.min(0)))
    assert (lone > 0.02).mean() < 1e-4


def test_each_size_is_half_the_one_before_and_ids_do_not_meet():
    rows = sizes(0.25, 0.008, 2.5, 0.7, 0.5, 2048)
    assert [r["radius"] for r in rows] == [0.25 / 2 ** k for k in range(5)]
    for a, b in zip(rows, rows[1:]):
        assert b["first"] == a["first"] + a["cells"] ** 2 * a["tries"] and b["thick"] < a["thick"] and b["share"] <= a["share"]
    assert all(r["radius"] * r["long"] <= 0.42 + 1e-9 for r in sizes(0.35, 0.01, 6, 1, 1, 512))       # never reaches itself round the tile
