"""Wear on laid pieces, shared by tiles, hex and ashlar. Mirror of patina/tex/wgsl/lib/wear.wgsl.

A machine cuts edges with a ruler; a laid, walked-on or rained-on piece has none left. k = 2 x wear, 0 = off.
A piece only ever loses material, so the layout, ids and uv stay. loss = k x 1.2 % of its smaller
side s, less for large slabs (/ (1 + 3 s), s in tile widths):

- the edge stays a straight line: it draws back by loss x (0.35 + 0.9 n), n only the grit of the material, 25 cells per
  piece and finer. A slow noise here would make it wavy, and no piece breaks like that;
- chips: single places, whole edge between them, where up to 10 loss more is gone, deepest in the middle of the break; only
  near an edge, more of them at the corners and on some pieces;
- corners are knocked off a little;
- the bevel is a little blunter here than there, and wider where a chip came off;
- the face tilts, swells and has a grain of its own: up to k x 23 % lower.

Every piece has its own noises (key), so no two are alike.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise

F32 = np.float32
U32 = np.uint32


def piece(key, U, V, at, d, corner, size, bevel, k, W):
    """(d, bevel, face) of the worn piece: texels to its border, texels, share of the height gone."""
    one, half, zero = F32(1.0), F32(0.5), F32(0.0)
    size = np.asarray(size, F32)
    loss = (k * F32(0.012) * size / (one + F32(3.0) * size / W)).astype(F32)
    n = np.clip(np.floor(F32(2.5) * W / size + half), F32(3.0), F32(256.0)).astype(np.int64)

    def nz(stream, mul, octaves, gain):
        sub = rng.hash_seed(key, stream)
        out = np.zeros(d.shape, F32)
        for m in np.unique(n):                                       # pieces of different sizes: a lattice each
            on = np.broadcast_to(n == m, d.shape)
            out[on] = noise(sub[on], U[on], V[on], int(m) * mul, W, octaves, gain)
        return out

    n10 = np.minimum(10 * n, 512)
    grit = np.zeros(d.shape, F32)
    for m in np.unique(n10):
        on = np.broadcast_to(n10 == m, d.shape)
        grit[on] = noise(rng.hash_seed(key, 1)[on], U[on], V[on], int(m), W, 5, 0.62)
    tip = (one - np.clip(corner / (F32(0.16) * size), zero, one) ** 2
           * (F32(3.0) - F32(2.0) * np.clip(corner / (F32(0.16) * size), zero, one))).astype(F32)
    bite = np.clip(F32(6) * (nz(2, 1, 8, 0.5) + F32(0.09) * tip - F32(0.24) + F32(0.05) * min(k, F32(2)) + F32(0.10) * rng.u01(rng.hash2(key, U32(7), U32(0)))), zero, one).astype(F32)
    r = np.clip(d / (F32(15.0) * loss + one), zero, one).astype(F32)
    rim = (one - r * r * (F32(3.0) - F32(2.0) * r)).astype(F32)
    out = (d - loss * (F32(0.35) + F32(0.9) * grit + F32(10.0) * bite * rim
                       + F32(1.2) * tip * tip * rim)).astype(F32)
    blunt = nz(3, 1, 5, 0.6)
    bev = (bevel * (one + F32(0.25) * min(k, one) * blunt) + half * loss * (half + half * blunt) + F32(2.5) * loss * bite * rim).astype(F32)
    a = (F32(6.2831853) * rng.u01(rng.hash2(key, U32(4), U32(0)))).astype(F32)
    tilt = (at[0] * np.cos(a) + at[1] * np.sin(a)).astype(F32)
    face = (k * (F32(0.05) * (F32(0.7) + tilt) + F32(0.10) * (half + nz(5, 1, 4, 0.5))
                 + F32(0.04) * (half + nz(6, 8, 7, 0.8)))).astype(F32)
    return out, bev, face
