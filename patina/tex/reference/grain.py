"""Grains, crusts and plates that fill a patch (colonies). Mirror of patina/tex/wgsl/lib/grain.wgsl.

The cells are worley cells (jitter 0.9), but the lattice they are measured in is bent by 1.1 x rough x a
fractal noise per axis (n cells per tile, eight octaves, down to the texel), so no border is a ruled line and
every grain has its own outline. ``border`` is the true distance to the border, not f2 - f1, so a gap between
grains is equally wide wherever two of them happen to sit close together.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise
from patina.tex.reference.worley import worley_at, worley_border

F32 = np.float32


def bend(key, u, v, n, k, W):
    """(x, y) offsets of the lattice in cells; k = 2 x rough."""
    a = F32(F32(0.55) * k)
    return (a * noise(rng.hash_seed(key, 61), u, v, n, W, 8, 0.6)).astype(F32), \
        (a * noise(rng.hash_seed(key, 62), u, v, n, W, 8, 0.6)).astype(F32)


def cell(s, U, V, n):
    """(f1, id, border) in cells at lattice coordinates U, V."""
    f1, _, ident = worley_at(s, U, V, n, F32(0.9), "euclid")
    return f1, ident, worley_border(s, U, V, n, 0.9, "euclid")
