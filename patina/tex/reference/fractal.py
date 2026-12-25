"""Fractal gradient noise shared by the nodes that build a whole material (masonry, recess, weather). Mirror of
patina/tex/wgsl/lib/fractal.wgsl."""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fbm import perlin_tilted
from patina.tex.reference.perlin import _grad, fade_quintic
from patina.tex.reference.value_noise import lattice_offset

F32 = np.float32
U32 = np.uint32


def tilted_at(sk, k: int, u, v, fk: int):
    """Raw tilted-lattice perlin of octave k (stream sk, fk cells per tile) at tile coords u, v.
    The same lattice and hashing as fbm (perlin_tilted), at any point instead of texel centres."""
    ox, oy = lattice_offset(sk)
    U = (u * F32(fk)).astype(F32)
    V = (v * F32(fk)).astype(F32)
    f = F32(fk)
    two = F32(2.0)
    if k % 2 == 0:
        A = (two * U + V) + ox
        B = ((two * V - U) + f) + oy
    else:
        A = ((two * U - V) + f) + ox
        B = (U + two * V) + oy
    return perlin_tilted(sk, A.astype(F32), B.astype(F32), fk, k)


def smooth(lo, hi, x):
    t = np.clip((x - F32(lo)) / F32(hi - lo), F32(0), F32(1))
    return (t * t * (F32(3) - F32(2) * t)).astype(F32)


def perlin(s, x, y, n):
    """Gradient noise at (x, y) in cells, n = (nx, ny) cells per tile, about -0.7..0.7; s may be an array."""
    ix, iy = np.floor(x), np.floor(y)
    fx, fy = (x - ix).astype(F32), (y - iy).astype(F32)
    x0, y0 = np.mod(ix.astype(np.int64), n[0]).astype(U32), np.mod(iy.astype(np.int64), n[1]).astype(U32)
    x1, y1 = np.mod(x0 + U32(1), U32(n[0])).astype(U32), np.mod(y0 + U32(1), U32(n[1])).astype(U32)

    def g(cx, cy, dx, dy):
        gx, gy = _grad(s, cx, cy)
        return (gx * dx + gy * dy).astype(F32)

    tx, ty = fade_quintic(fx), fade_quintic(fy)
    a, b = g(x0, y0, fx, fy), g(x1, y0, fx - F32(1), fy)
    c, d = g(x0, y1, fx, fy - F32(1)), g(x1, y1, fx - F32(1), fy - F32(1))
    top, bot = a + (b - a) * tx, c + (d - c) * tx
    return (top + (bot - top) * ty).astype(F32)


def octave(s, U, V, n: int, o: int):
    """Octave o with n cells per tile. As perlin, but on a grid turned by 27 degrees, the other way in every second octave: a grid along
    the axes shows as a weave of fine horizontal and vertical lines. The turned grid still repeats with the tile."""
    U, V = np.asarray(U, F32), np.asarray(V, F32)
    if n < 2:
        sh = F32(0.5) * F32(o + 1) * F32(0.618)
        return perlin(s, (U * F32(n) + sh).astype(F32), (V * F32(n) + sh).astype(F32), (n, n))
    return tilted_at(s, o, U, V, max(int(np.floor(n / 2.236068 + 0.5)), 1))


def noise(key, U, V, f, W, octaves, gain):
    """Fractal gradient noise around 0 (about -0.5..0.5), f cells per tile (a pair: per axis); octaves finer than the
    texels fade out."""
    f = (int(f), int(f)) if np.isscalar(f) else (int(f[0]), int(f[1]))
    U, V = np.broadcast_arrays(np.asarray(U, F32), np.asarray(V, F32))
    out, amp, total = np.zeros(U.shape, F32), F32(1), F32(0)
    for o in range(octaves):
        n = (f[0] << o, f[1] << o)
        w = F32(np.clip(F32(2.0) - F32(max(n)) / W * F32(2.0), 0, 1))
        if w > 0:
            k = rng.hash_seed(key, U32(o))
            if n[0] == n[1]:
                v = octave(k, U, V, n[0], o)
            else:                                    # shifted by a part of a cell: gradient noise is 0 on its lattice points
                sh = F32(0.5) * F32(o + 1) * F32(0.618)
                v = perlin(k, (U * F32(n[0]) + sh).astype(F32), (V * F32(n[1]) + sh).astype(F32), n)
            out = (out + amp * w * v).astype(F32)
        total, amp = F32(total + amp), F32(amp * F32(gain))
    return (out / total).astype(F32)
