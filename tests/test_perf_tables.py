"""The vectorised host-side tables must equal the original loops bit for bit.

The original scatter bucket loop and scratches' np.unique are kept here as the reference."""

import math

import numpy as np
import pytest

from patina.core.registry import Context, get_registry
from patina.tex.reference import scatter as SC
from patina.tex.reference import scratches as SR


def _scatter_table_loop(ctx, shape, softness, st):
    """The original build_table, unchanged."""
    w, h = ctx.size
    n = len(st["x"])
    fw = SC.edge_width(shape, softness, st)
    R = SC.extent(shape, st, fw)
    rmax = float(R.max()) if n else 1.0
    G = int(max(1, min(64, w // max(1, int(math.ceil(2.0 * rmax))), int(math.ceil(math.sqrt(max(n, 1)) * 2)))))
    cs_x, cs_y = w / G, h / G
    cells: list[list[int]] = [[] for _ in range(G * G)]
    for k in range(n):
        x0 = int(math.floor((float(st["x"][k]) - float(R[k])) / cs_x))
        x1 = int(math.floor((float(st["x"][k]) + float(R[k])) / cs_x))
        y0 = int(math.floor((float(st["y"][k]) - float(R[k])) / cs_y))
        y1 = int(math.floor((float(st["y"][k]) + float(R[k])) / cs_y))
        xs = range(G) if x1 - x0 + 1 >= G else sorted({c % G for c in range(x0, x1 + 1)})
        ys = range(G) if y1 - y0 + 1 >= G else sorted({c % G for c in range(y0, y1 + 1)})
        for cy in ys:
            for cx in xs:
                cells[cy * G + cx].append(k)
    total = sum(len(c) for c in cells)
    tab = np.zeros((G * G + 2 * max(total, 1), 4), dtype=np.float32)
    pos = 0
    base = G * G
    for ci, lst in enumerate(cells):
        tab[ci, 0] = pos
        tab[ci, 1] = len(lst)
        for k in lst:
            r = base + 2 * pos
            tab[r] = (st["x"][k], st["y"][k], st["c"][k], st["s"][k])
            tab[r + 1] = (st["hl"][k], st["hw"][k], st["v"][k], float(k))
            pos += 1
    return G, tab


def _scatter_cases():
    rng = np.random.default_rng(5)
    d = get_registry().lookup("scatter")
    cases = []
    for i in range(40):
        size = int(rng.choice([16, 64, 256, 512, 2048]))
        p = d.full_params({
            "count": int(rng.choice([0, 1, 3, 50, 400, 3000])) or 1,
            "size": float(rng.uniform(0.001, 0.2)), "shape": str(rng.choice(SC.STAMP_SHAPES)),
            "scale": (float(rng.uniform(0, 0.5)), float(rng.uniform(0.5, 1))),
            "aspect": float(rng.uniform(0.02, 1)), "softness": float(rng.uniform(0, 1)),
            "evenness": float(rng.choice([0.0, 0.5, 1.0])), "seed": int(rng.integers(0, 1000))})
        cases.append((size, p, bool(i % 5 == 0)))
    return cases


@pytest.mark.parametrize("size,p,has_stamp", _scatter_cases())
def test_scatter_table_matches_loop(size, p, has_stamp):
    ctx = Context(size=(size, size), seed=7, wrap=True)
    st = SC.scatter_stamps(ctx, p, has_stamp)
    shape = "stamp" if has_stamp else p["shape"]
    g0, t0 = _scatter_table_loop(ctx, shape, p["softness"], st)
    g1, t1 = SC.build_table(ctx, shape, p["softness"], st)
    assert g0 == g1
    assert t0.dtype == t1.dtype and t0.shape == t1.shape
    assert t0.tobytes() == t1.tobytes()


def test_scatter_table_empty():
    ctx = Context(size=(64, 64), seed=0, wrap=True)
    st = {k: np.zeros(0, np.float32) for k in ("x", "y", "c", "s", "hl", "hw", "v")}
    g0, t0 = _scatter_table_loop(ctx, "disc", 0.1, st)
    g1, t1 = SC.build_table(ctx, "disc", 0.1, st)
    assert g0 == g1 and t0.tobytes() == t1.tobytes()


def test_unique_sorted_matches_np_unique():
    rng = np.random.default_rng(3)
    for n in (0, 1, 2, 17, 5000):
        a = rng.integers(0, max(1, n // 3), n).astype(np.int64)
        assert np.array_equal(SR.unique_sorted(a), np.unique(a))
    d = get_registry().lookup("scratches")
    ctx = Context(size=(512, 512), seed=4, wrap=True)
    h = SR.hairlines(ctx, d.full_params({"count": 200, "seed": 9}))
    assert len(h["x"]) and SR.build_table(ctx, h)[1].dtype == np.float32
