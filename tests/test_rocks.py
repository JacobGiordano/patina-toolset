"""rocks: what the generated node checks cannot see: how the stones are packed, and that they are stones, not cut solids."""

from types import SimpleNamespace

import numpy as np
import pytest

from patina.tex.reference import rocks as R

BASE = dict(size=0.12, smallest=0.01, large=0.4, amount=0.95, patchy=0.3, chunky=0.45, rough=0.5, rounding=0.0, seed=3)


def render(n=256, inputs=None, **kw):
    p = {**BASE, **kw}
    ctx = SimpleNamespace(size=(n, n), seed=np.uint32(1))
    return R.rocks(ctx, inputs or {}, {**p, "size": p["size"] * n, "smallest": p["smallest"] * n})


@pytest.mark.parametrize("size", [0.02, 0.06, 0.11, 0.195, 0.2])
def test_no_stone_reaches_past_the_next_cell(size):
    """Each texel looks one cell around: a stone that reaches further is cut off in a ruled line (seen at size 0.195)."""
    for n, rk, _ in R.place(7, size, 0.005, 0.5, 1.0, 0.5):
        assert n == 3 or 1 / n >= R.REACH * rk * 0.999, (n, rk)       # three cells: the whole tile is looked at


def test_large_stones_keep_clear_of_each_other():
    layers = R.place(7, 0.1, 0.02, 1.0, 1.0, 0.0)
    n, _, cells = layers[0]
    r = cells[..., 0]
    ks = R.rng.hash_seed(R.U32(7), R.U32(10))
    iy, ix = np.nonzero(r)
    h = R.rng.hash2(ks, ix.astype(R.U32), iy.astype(R.U32))
    xy = np.stack([(ix + R._u(h, 0)) / n, (iy + R._u(h, 1)) / n], -1)
    d = xy[:, None] - xy[None]
    d = np.hypot(*np.moveaxis(d - np.round(d), -1, 0)) + np.eye(len(xy))
    assert len(xy) > 5 and d.min() > 0.8 * r[iy, ix].min()


def test_smaller_smallest_fills_the_gaps():
    coarse, fine = (render(smallest=s, patchy=0.0)["ground"].mean() for s in (0.05, 0.01))
    assert fine < 0.6 * coarse


def test_density_keeps_stones_whole_and_clears_the_rest():
    n, half = 256, np.zeros((256, 256), np.float32)
    half[:, : n // 2] = 1
    full, some, none = render()["id"], render(inputs={"density": half})["id"], render(inputs={"density": half * 0})
    assert none["ground"].min() == 1
    assert (some[:, 170:215] > 0).mean() < 0.05 < 0.5 < (some[:, 40:90] > 0).mean()
    kept = np.intersect1d(some, full)                                  # the same stones, none new
    assert set(np.unique(some)) - set(kept) <= {0} or len(kept) > 0.5 * len(np.unique(some))


def _stones(layers, seed):
    """x, y, radius, height it rests at, lean (n, 2) of all stones, tile widths."""
    out = []
    for k, (n, _, c) in enumerate(layers):
        ks = R.rng.hash_seed(R.U32(seed), R.U32(10 + k))
        iy, ix = np.nonzero(c[..., 0])
        h = R.rng.hash2(ks, ix.astype(R.U32), iy.astype(R.U32))
        out.append(np.stack([(ix + R._u(h, 0)) / n, (iy + R._u(h, 1)) / n, *c[iy, ix].T], -1))
    return np.concatenate(out)


def test_in_a_heap_stones_lie_on_others_and_lean_away_from_them():
    even, heaps = (_stones(R.place(7, 0.05, 0.01, 1.0, 1.0, p), 7) for p in (0.0, 1.0))
    big = [s[s[:, 2] > 0.02] for s in (even, heaps)]
    lifted = [(s[:, 3] > 0.1 * s[:, 2].max()).mean() for s in big]
    assert lifted[1] > 1.7 * lifted[0] and lifted[1] > 0.25, lifted
    up = heaps[(heaps[:, 3] > 0) & (np.hypot(heaps[:, 4], heaps[:, 5]) > 0.3)]
    assert len(up) > 30
    away = 0
    for x, y, r, _, lx, ly in up:                                        # the larger neighbour it rests on lies uphill
        d = np.array([x, y]) - heaps[:, :2]
        d -= np.round(d)
        dist = np.hypot(*d.T)
        near = (heaps[:, 2] > r) & (dist < 1.9 * (heaps[:, 2] + r))
        away += bool(near.any() and ((d[near] @ np.array([lx, ly])) / dist[near] > 0.9 * np.hypot(lx, ly)).any())
    assert away > 0.95 * len(up)


def test_a_stone_has_several_faces_and_each_its_own_number():
    out = render(512, size=0.2, smallest=0.1, large=1.0, chunky=0.6, patchy=0.0)
    face, stone = out["face"], out["id"]
    assert ((face == 0) == (stone == 0)).all() and (face[stone > 0] // 16 == stone[stone > 0]).all()
    n = []
    for s in np.unique(stone[stone > 0]):
        f, c = np.unique(face[(stone == s) & (face % 16 >= R.SIDES)], return_counts=True)
        if c.sum() > 2000:
            n.append((c > 0.05 * c.sum()).sum())
    assert len(n) > 3 and np.median(n) >= 3, n                         # not one plate


def test_same_stones_at_every_render_size():
    a, b = render(128)["id"], render(384)["id"][1::3, 1::3]
    assert (a == b).mean() > 0.93


def test_faces_are_not_flat_and_outlines_not_ruled():
    """With no surface noise at all (rough = 0) a face still curves: the look must not fall back to cut polygons."""
    out = render(512, rough=0.0, size=0.2, smallest=0.1, large=1.0, chunky=0.6)
    h, stone = out["height"].astype(np.float64) * 0.2 * 512, out["face"]        # within one face
    same = np.ones_like(stone, bool)
    for s, ax in ((8, 0), (-8, 0), (8, 1), (-8, 1)):
        same &= np.roll(stone, s, ax) == stone
    bend = np.abs(np.roll(h, 8, 1) - 2 * h + np.roll(h, -8, 1))[same & (stone > 0)]       # texels over a span of 16
    assert np.median(bend) > 0.1
    keep = R.BEND, R.CURVE, R.BREAK
    try:
        R.BEND = R.CURVE = R.BREAK = R.F32(0)
        g = render(512, rough=0.0, size=0.2, smallest=0.1, large=1.0, chunky=0.6)["height"].astype(np.float64) * 0.2 * 512
    finally:
        R.BEND, R.CURVE, R.BREAK = keep
    flat = np.abs(np.roll(g, 8, 1) - 2 * g + np.roll(g, -8, 1))[same & (stone > 0)]
    print("median bend", np.median(bend), "cut solids", np.median(flat))
    assert np.median(flat) < 0.3 * np.median(bend)
