"""numpy reference for the blur node, and the host maths it shares with it.

Two paths:

- direct: sigma <= DECIMATE_ABOVE texels. Separable periodic Gaussian, x pass then
  y pass, taps out to ceil(3 sigma).
- decimate: sigma above that. Box-downsample by a power-of-two factor f, blur at
  the low resolution with the remaining sigma, then wrapped bilinear upsample.
  The box (variance (f^2 - 1) / 12) and the bilinear tent (variance f^2 / 6) are
  subtracted from the requested variance, so the total spread stays sigma.
  Roll invariance on this path holds to about 1/255, and exactly for shifts that
  are multiples of f.

Both the node (patina/tex/nodes/blur.py) and this reference call ``blur_plan`` and
``gaussian_weights``, so the GPU and numpy use the same taps.
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference.poly import store, type_of

F32 = np.float32
DECIMATE_ABOVE = 8.0   # texels
MIN_LOW_SIZE = 8       # never decimate below this edge


def gaussian_weights(sigma: float) -> np.ndarray:
    """Normalised float32 taps for sigma in texels; radius ceil(3 sigma)."""
    if sigma < 1e-3:
        return np.ones(1, dtype=F32)
    r = max(1, int(math.ceil(3.0 * sigma)))
    k = np.arange(-r, r + 1, dtype=np.float64)
    w = np.exp(-0.5 * (k / sigma) ** 2)
    return (w / w.sum()).astype(F32)


def blur_plan(sigma: float, size: int) -> tuple[int, float]:
    """(decimation factor f, sigma at the low resolution in low texels). f = 1: direct."""
    sigma = float(sigma)
    if sigma <= DECIMATE_ABOVE:
        return 1, sigma
    f = 2 ** int(math.ceil(math.log2(sigma / DECIMATE_ABOVE)))
    while f > 1 and size // f < MIN_LOW_SIZE:
        f //= 2
    if f == 1:
        return 1, sigma
    var = sigma * sigma - (f * f - 1) / 12.0 - f * f / 6.0
    return f, math.sqrt(max(var, 0.0)) / f


def blur_axis(img: np.ndarray, w: np.ndarray, axis: int) -> np.ndarray:
    """One periodic pass, same tap order as blur_axis in blur.wgsl."""
    r = (len(w) - 1) // 2
    acc = np.zeros_like(img, dtype=F32)
    for i, k in enumerate(range(-r, r + 1)):
        acc += w[i] * np.roll(img, -k, axis=axis)
    return acc


def box_down(img: np.ndarray, f: int) -> np.ndarray:
    h, w = img.shape[:2]
    acc = np.zeros((h // f, w // f) + img.shape[2:], dtype=F32)
    for j in range(f):
        for i in range(f):
            acc += img[j::f, i::f]
    return (acc * F32(1.0 / (f * f))).astype(F32)


def bilinear_up(img: np.ndarray, f: int) -> np.ndarray:
    """Wrapped bilinear upsample by f; texel centres as in common.wgsl bilinear_wrap."""
    h, w = img.shape[:2]

    def axis(n):
        c = (np.arange(n * f, dtype=F32) + F32(0.5)) / F32(n * f) * F32(n) - F32(0.5)
        i0 = np.floor(c)
        t = (c - i0).astype(F32)
        i0 = i0.astype(np.int64) % n
        return i0, (i0 + 1) % n, t

    y0, y1, ty = axis(h)
    x0, x1, tx = axis(w)
    tx = tx[None, :]
    ty = ty[:, None]
    if img.ndim == 3:
        tx = tx[..., None]
        ty = ty[..., None]
    a = img[y0][:, x0]
    b = img[y0][:, x1]
    c = img[y1][:, x0]
    d = img[y1][:, x1]
    top = a + (b - a) * tx
    bot = c + (d - c) * tx
    return (top + (bot - top) * ty).astype(F32)


def blur_field(img: np.ndarray, sigma: float) -> np.ndarray:
    img = img.astype(F32)
    f, s = blur_plan(sigma, img.shape[1])
    if f > 1:
        img = box_down(img, f)
    w = gaussian_weights(s)
    out = blur_axis(blur_axis(img, w, axis=1), w, axis=0)
    if f > 1:
        out = bilinear_up(out, f)
    return out


def blur(ctx, inputs, params):
    """Gray or Color (all four channels blurred, then A = 1 for Color, as store_dst does)."""
    t = type_of(ctx, "x", inputs["x"])
    out = blur_field(inputs["x"], params["sigma"])
    return {"out": out if t == "Gray" else store(out, t)}
