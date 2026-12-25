"""Shared numpy helpers for the spatial / height / distance nodes.

Each helper mirrors a WGSL helper in patina/tex/wgsl/common.wgsl:

| numpy | WGSL |
|---|---|
| ``sample_off(img, oy, ox)`` | ``sample_off(t, p, o, n)``: bilinear read at integer texel p plus a float offset o (texels), wrapped |
| ``wrap_delta(d, n)`` | ``wrap_delta(d, n)``: signed periodic difference in [-n/2, n/2] |

Field conventions: Gray arrays are (h, w); Color arrays (h, w, 4). Offsets are
(dy, dx) in texels, either scalars (same for every texel) or (h, w) arrays.
"""

from __future__ import annotations

import numpy as np

F32 = np.float32


def as_f32(a) -> np.ndarray:
    return np.asarray(a, dtype=F32)


def _grid(h, w):
    Y, X = np.meshgrid(np.arange(h, dtype=np.int64), np.arange(w, dtype=np.int64), indexing="ij")
    return Y, X


def sample_off(img: np.ndarray, oy, ox) -> np.ndarray:
    """Bilinear, wrapped: value at texel (y, x) + (oy, ox). Mirrors sample_off() in WGSL.

    ``a + (b - a) * w`` order, x first, then y (as the shaders do).
    """
    img = as_f32(img)
    h, w = img.shape[:2]
    oy = as_f32(oy)
    ox = as_f32(ox)
    fy = np.floor(oy)
    fx = np.floor(ox)
    wy = (oy - fy).astype(F32)
    wx = (ox - fx).astype(F32)
    Y, X = _grid(h, w)
    y0 = (Y + fy.astype(np.int64)) % h
    x0 = (X + fx.astype(np.int64)) % w
    y1 = (y0 + 1) % h
    x1 = (x0 + 1) % w
    if img.ndim == 3:
        wx = np.broadcast_to(wx, (h, w))[..., None]
        wy = np.broadcast_to(wy, (h, w))[..., None]
    a = img[y0, x0]
    b = img[y0, x1]
    c = img[y1, x0]
    d = img[y1, x1]
    top = a + (b - a) * wx
    bot = c + (d - c) * wx
    return (top + (bot - top) * wy).astype(F32)


def wrap_delta(d: np.ndarray, n: int) -> np.ndarray:
    """Signed periodic difference of integer coordinates, in (-n/2, n/2]."""
    d = np.asarray(d, dtype=np.int64)
    d = ((d % n) + n) % n
    return np.where(d > n // 2, d - n, d)


def roll_get(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Wrapped integer read: result[y, x] = img[y + dy, x + dx]."""
    return np.roll(img, (-dy, -dx), axis=(0, 1))


def like_input(ctx, name: str, inp: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Polymorphic output in the type of input `name`: Gray stays (h, w); a Color result
    (computed on all four channels) gets A = 1, as the generated store_<out>() does."""
    from patina.tex.reference.poly import type_of

    out = np.asarray(out, dtype=F32)
    if type_of(ctx, name, inp) == "Color":
        out = out.copy()
        out[..., 3] = 1.0
    return out
