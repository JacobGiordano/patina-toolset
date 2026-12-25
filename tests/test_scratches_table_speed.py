"""Sheet speed fix: scratches' bucket table must equal the version before it bit for bit.

The previous build_table is kept here as the reference."""

import numpy as np
import pytest

from patina.core.registry import Context, get_registry
from patina.tex.reference import scratches as SR

F32 = np.float32


def build_table_before(ctx, hlines):
    """(grid G, table float32 (rows, 4)) for scratches.wgsl."""
    w, h = ctx.size
    G = SR.grid_size(w)
    cs = w / G
    n = len(hlines["x"])
    cell_ids, hair_ids = [], []
    if n:
        step = cs / 2.0
        hl = hlines["hl"].astype(np.float64)
        nst = np.ceil(2.0 * hl / step).astype(np.int64) + 1
        total = int(nst.sum())
        hid = np.repeat(np.arange(n), nst)
        first = np.repeat(np.cumsum(nst) - nst, nst)
        j = np.arange(total) - first
        t = np.clip(-1.0 + 2.0 * j / np.maximum(nst[hid] - 1, 1), -1.0, 1.0)
        lx = t * hl[hid]
        ly = hlines["bend"].astype(np.float64)[hid] * (1.0 - t * t)
        c = hlines["c"].astype(np.float64)[hid]
        s = hlines["s"].astype(np.float64)[hid]
        px = hlines["x"].astype(np.float64)[hid] + c * lx - s * ly
        py = hlines["y"].astype(np.float64)[hid] + s * lx + c * ly
        # reach: half width + 1 texel + the distance from a texel to its nearest step point
        # (half a step along, slope of the bend at most 1, so step / 2 * sqrt 2)
        # (version 3: rough grooves reach further out, k = 0 is the plain line)
        m = hlines["hw"].astype(np.float64)[hid] * (1.0 + SR.REACH * hlines["k"]) + hlines["wander"] + 1.0 + 0.75 * step
        x0 = np.floor((px - m) / cs).astype(np.int64)
        x1 = np.floor((px + m) / cs).astype(np.int64)
        y0 = np.floor((py - m) / cs).astype(np.int64)
        y1 = np.floor((py + m) / cs).astype(np.int64)
        span = int(max((x1 - x0).max(), (y1 - y0).max())) + 1
        for dy in range(span):
            for dx in range(span):
                cx, cy = x0 + dx, y0 + dy
                ok = (cx <= x1) & (cy <= y1)
                cell_ids.append((cy[ok] % G) * G + (cx[ok] % G))
                hair_ids.append(hid[ok])
        cells = np.concatenate(cell_ids)
        hairs = np.concatenate(hair_ids)
        key = SR.unique_sorted(cells * np.int64(n) + hairs)
        cells, hairs = key // n, key % n
    else:
        cells = hairs = np.zeros(0, np.int64)
    counts = np.bincount(cells, minlength=G * G)
    starts = np.cumsum(counts) - counts
    nidx = len(hairs)
    idx_rows = max(1, (nidx + 3) // 4)
    base_rec = G * G + idx_rows
    tab = np.zeros((base_rec + 3 * max(n, 1), 4), dtype=F32)
    tab[:G * G, 0] = starts
    tab[:G * G, 1] = counts
    flat = np.zeros(idx_rows * 4, dtype=F32)
    flat[:nidx] = hairs
    tab[G * G:base_rec] = flat.reshape(idx_rows, 4)
    if n:
        r = base_rec + 3 * np.arange(n)
        tab[r] = np.stack([hlines["x"], hlines["y"], hlines["c"], hlines["s"]], -1)
        tab[r + 1] = np.stack([hlines["hl"], hlines["hw"], hlines["depth"], hlines["bend"]], -1)
        tab[r + 2] = np.stack([hlines["scx"], hlines["scy"], hlines["hb"].astype(F32),
                               hlines["stroke"].astype(F32)], -1)
    return G, tab



def _cases():
    rs = np.random.default_rng(17)
    out = []
    for i in range(40):
        size = int(rs.choice([32, 64, 128, 256, 512, 1024]))
        p = {"count": int(rs.integers(0, 400)), "bundle_size": int(rs.choice([1, 2, 6, 20])),
             "bundle_width": float(rs.uniform(0, 0.08)), "fan": float(rs.uniform(0, 20)),
             "length": tuple(sorted(float(v) for v in rs.uniform(0, 0.5, 2))),
             "width": float(rs.uniform(0.0005, 0.03)), "width_var": float(rs.random()),
             "angle": float(rs.uniform(-180, 180)), "angle_spread": float(rs.uniform(0, 360)),
             "curve": float(rs.random()), "seed": int(rs.integers(0, 1000))}
        out.append((size, p))
    return out


@pytest.mark.parametrize("size,p", _cases())
def test_scratches_table_matches_before(size, p):
    d = get_registry().lookup("scratches")
    ctx = Context(size=(size, size), seed=11, wrap=True)
    h = SR.hairlines(ctx, d.full_params(p))
    g0, t0 = build_table_before(ctx, h)
    g1, t1 = SR.build_table(ctx, h)
    assert g0 == g1 and t0.dtype == t1.dtype and t0.shape == t1.shape and t0.tobytes() == t1.tobytes()


@pytest.mark.parametrize("recipe", ["presets/leather_folds.pat", "tests/data/painted_metal.pat"])
def test_scratches_table_of_presets(recipe):
    from pathlib import Path

    from patina import cli

    d = get_registry().lookup("scratches")
    doc, _, _ = cli.load(str(Path(__file__).resolve().parents[1] / recipe))
    for n in doc["nodes"]:
        if n["type"] != "scratches":
            continue
        for size in (256, 512, 2048):
            ctx = Context(size=(size, size), seed=doc.get("seed", 0), wrap=True)
            h = SR.hairlines(ctx, d.full_params(n["params"]))
            assert build_table_before(ctx, h)[1].tobytes() == SR.build_table(ctx, h)[1].tobytes()
