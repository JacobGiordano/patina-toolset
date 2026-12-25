"""How a crack breaks, shared by fractures and crack_line: a centre line crooked down to the texel, two walls that differ
from each other, stretches that open and close, lips broken out here and there. Mirror of patina/tex/wgsl/lib/crack.wgsl."""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise, smooth

F32 = np.float32


def strength(rough) -> np.float32:
    """0 = the exact groove; 1 at rough = 0.5."""
    return F32(F32(2.0) * F32(rough))


def pieces(width, W) -> int:
    """Pieces per tile that the lips break into: each about 3 crack widths long (width in texels, W texels across)."""
    return min(max(int(F32(W) / (F32(3.0) * max(F32(width), F32(0.01))) + F32(0.5)), 4), 512)


def bend(key, U, V, f, W):
    """Offset of the centre line, about +-0.3 on each axis, f bends per tile and finer."""
    return noise(rng.hash_seed(key, 71), U, V, f, W, 9, 0.48), noise(rng.hash_seed(key, 72), U, V, f, W, 9, 0.48)


def opening(key, U, V, f, k, W):
    """Factor on the width: the crack opens and closes along its way."""
    return np.maximum(F32(1.0) + F32(1.6) * k * noise(rng.hash_seed(key, 73), U, V, f, W, 5, 0.6), F32(0.2)).astype(F32)


def wall(key, U, V, n, k, W):
    """One wall (its own key, may be an array): (factor on the half width, 0..1 how far the lip has broken out)."""
    edge = noise(rng.hash_seed(key, 74), U, V, n, W, 7, 0.62)
    lip = noise(rng.hash_seed(key, 75), U, V, max(n // 2, 2), W, 6, 0.55)
    return (np.maximum(F32(1.0) + F32(0.9) * k * edge, F32(0.2)).astype(F32),
            (min(k, F32(1.5)) * smooth(0.08, 0.22, lip)).astype(F32))


def groove(d, hw):
    """V groove (texels): 1 at the centre line, 0 at the half width; under a texel it stays a texel wide and gets fainter."""
    one = F32(1.0)
    return (np.minimum(hw, one) * np.clip(one - d / np.maximum(hw, one), F32(0.0), one)).astype(F32)


def broken(d, hw, w):
    """The groove with a wall from wall(): steep to the bottom, shallow where the lip is gone."""
    return np.maximum(groove(d, hw * w[0]), F32(0.5) * np.minimum(w[1], F32(1.0)) * groove(d, hw * (w[0] + F32(1.6) * w[1]))).astype(F32)


def grit(key, U, V, n, k, W):
    """Factor on the depth: loose grit and broken faces on the walls."""
    return (F32(1.0) + F32(0.7) * k * noise(rng.hash_seed(key, 76), U, V, n * 2, W, 8, 0.7)).astype(F32)
