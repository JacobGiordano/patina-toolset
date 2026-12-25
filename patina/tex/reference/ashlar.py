"""numpy reference for ashlar (patina/tex/wgsl/pattern/ashlar.wgsl): stone blocks in courses of
different heights, blocks of different lengths in each course.

Courses: count[1] of them from the image's top edge down; course j is w_j = 1 + course_var x (2 u_j - 1)
tall (u_j = u01(hash2(hash_seed(s, 4), j, 0)), s the node's stream), scaled so they fill the tile; the
borders (tile fractions, b_0 = 0, b_count = 1) are the node's table. Blocks: as planks, count[0] slots per
course, block k ends at k + 0.5 + (h - 0.5) x length_var, the course shifted by row_offset x
((j odd) - 1/2) slots. size_var, corner and wear as in tiles. Outputs as tiles.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.wear import piece

F32 = np.float32


def course_table(ctx, p) -> np.ndarray:
    cy = int(p["count"][1])
    s = rng.hash_seed(ctx.seed, p["seed"])
    u = rng.u01(rng.hash2(rng.hash_seed(s, 4), np.arange(cy, dtype=np.uint32), np.uint32(0))).astype(np.float64)
    w = 1.0 + float(p["course_var"]) * (2.0 * u - 1.0)
    b = np.concatenate([[0.0], np.cumsum(w) / w.sum()])
    b[-1] = 1.0
    return b.astype(F32)


def _uv(n):
    return ((np.arange(n, dtype=F32) + F32(0.5)) / F32(n)).astype(F32)


def ashlar(ctx, inputs, p):
    w, h = ctx.size
    W, H = F32(w), F32(h)
    cx, cy = int(p["count"][0]), int(p["count"][1])
    one, half, zero = F32(1.0), F32(0.5), F32(0.0)
    s = rng.hash_seed(ctx.seed, p["seed"])
    tb = course_table(ctx, p)
    u = np.broadcast_to(_uv(w)[None, :], (h, w))
    v = np.broadcast_to(_uv(h)[:, None], (h, w))
    j = np.zeros((h, w), dtype=np.int64)
    for k in range(1, cy):
        j = np.where(v >= tb[k], k, j)
    b0, b1 = tb[j], tb[j + 1]
    fy = ((v - b0) / (b1 - b0)).astype(F32)
    sw = (W / F32(cx)).astype(F32)
    sh = (H * (b1 - b0)).astype(F32)
    lv = F32(p["length_var"])
    sb = rng.hash_seed(s, 1)
    xp = (u * F32(cx) - F32(p["row_offset"]) * ((j & 1).astype(F32) - half)).astype(F32)
    k0 = np.floor(xp).astype(np.int64)
    c0 = (xp - (k0.astype(F32) + half)).astype(F32)

    def off(k):
        hh = rng.u01(rng.hash2(sb, np.mod(k, cx).astype(np.uint32), j.astype(np.uint32)))
        return ((hh - half) * lv).astype(F32)

    e0, e1, em = off(k0), off(k0 + 1), off(k0 - 1)
    right = c0 >= e0
    board = np.where(right, k0 + 1, k0)
    dl = np.where(right, c0 - e0, (c0 + one).astype(F32) - em).astype(F32)
    dr = np.where(right, (one - c0).astype(F32) + e1, e0 - c0).astype(F32)
    span = np.where(right, one + (e1 - e0).astype(F32), one + (e0 - em).astype(F32)).astype(F32)
    i = np.mod(board, cx)
    fx = (dl / span).astype(F32)
    dx = (np.minimum(dl, dr) * sw).astype(F32)
    dy = (np.minimum(fy, one - fy) * sh).astype(F32)
    hm = (half * np.minimum((one - lv) * sw, sh)).astype(F32)
    sv_ = float(p["size_var"])
    if sv_ > 0:
        sv = rng.hash_seed(s, 3)
        iu, ju = i.astype(np.uint32), j.astype(np.uint32)
        mx = (half * F32(sv_) * sw).astype(F32)
        my = (half * F32(sv_) * sh).astype(F32)
        al, ar, at, ab = ((m * rng.u01(rng.hash3(sv, iu, ju, k))).astype(F32)
                          for m, k in ((mx, 0), (mx, 1), (my, 2), (my, 3)))
        dx = np.minimum((dl * sw).astype(F32) - al, (dr * sw).astype(F32) - ar).astype(F32)
        dy = np.minimum((fy * sh).astype(F32) - at, ((one - fy) * sh).astype(F32) - ab).astype(F32)
        hm = (half * np.minimum(((one - lv) * sw - al - ar).astype(F32), (sh - at - ab).astype(F32))).astype(F32)
    d = np.minimum(dx, dy).astype(F32)
    g = (half * F32(p["gap"])).astype(F32)
    if float(p["corner"]) > 0:
        rc = (np.minimum(F32(p["corner"]), np.maximum(hm - g, zero)) + g).astype(F32)
        qx, qy = (rc - dx).astype(F32), (rc - dy).astype(F32)
        rd = (rc - np.sqrt(qx * qx + qy * qy)).astype(F32)
        d = np.where((qx > 0) & (qy > 0), rd, d).astype(F32)
    bevel, face = F32(p["bevel"]), zero
    if p["wear"] > 0:
        key = rng.hash2(rng.hash_seed(s, 9), i.astype(np.uint32), j.astype(np.uint32))
        d, bevel, face = piece(key, u, v, (fx - half, fy - half), d, np.maximum(dx, dy), np.minimum((span * sw).astype(F32), sh),
                               bevel, F32(F32(2.0) * F32(p["wear"])), W)
    din = (d - g).astype(F32)
    be = np.maximum(np.minimum(np.maximum(bevel, one), hm - g), F32(1e-4)).astype(F32)
    t = np.clip(din / be, zero, one).astype(F32)
    prof = (t * t * (F32(3.0) - F32(2.0) * t)).astype(F32)
    top = (one - F32(p["height_var"]) * rng.u01(rng.hash2(s, i.astype(np.uint32), j.astype(np.uint32)))).astype(F32)
    return {"height": (prof * top * (one - face)).astype(F32), "id": (1 + j * cx + i).astype(np.uint32),
            "edge": (one - prof).astype(F32), "uv": np.stack([fx, fy], axis=-1).astype(F32),
            "parity": ((i + j) % 2).astype(F32)}
