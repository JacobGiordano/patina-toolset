"""numpy reference for warp (patina/tex/wgsl/filter/warp.wgsl).

x is Gray or Color (the same maths on every channel). Output at texel p = x sampled (wrapped manual bilinear, internals 3.2) at
p + d, with d in texels (``amount`` arrives in texels, internals 4.3):

- ``by`` (Vec2) bound: d += amount * by.xy (by components in [-1, 1] move a
  texel by up to amount; a constant by just shifts the whole tile).
- ``by_slope`` (Gray) bound: g = its gradient in height per tile width
  (wrapped central differences), d += amount * g / max(|g|, 1): every texel
  reads from up to ``amount`` uphill, so features slide downhill; flat spots
  (|g| < 1) move less.
- neither bound: the built-in noise. Two independent perlin sums (x and y),
  octaves at freq * 2^k cells per tile with amplitude 0.5^k, each octave on
  its own stream and lattice offset, band-limited like fbm, divided by the
  sum of all amplitudes so each component is in [-1, 1]:
  d = amount * (nx, ny).
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import poly, rng
from patina.tex.reference.fbm import octave_weight, perlin_at
from patina.tex.reference.value_noise import lattice_coord, lattice_offset

F32 = np.float32

AXIS_STREAM = 0x5741  # hash_seed(s, AXIS_STREAM + axis) per offset component


def warp_noise(s, w: int, h: int, freq: int, octaves: int, axis: int):
    sa = rng.hash_seed(s, AXIS_STREAM + axis)
    acc = np.zeros((h, w), F32)
    total = F32(0.0)
    a = F32(1.0)
    n_tex = min(w, h)
    for k in range(octaves):
        fk = freq << k
        wk = octave_weight(k, fk, n_tex)
        if wk > 0:
            sk = rng.hash_seed(sa, k)
            ox, oy = lattice_offset(sk)
            U, V = np.meshgrid(lattice_coord(w, fk, ox), lattice_coord(h, fk, oy), indexing="xy")
            n = perlin_at(sk, U, V, fk) * F32(1.41421356)
            acc = (acc + F32(a * wk) * n).astype(F32)
        total = F32(total + a)
        a = F32(a * F32(0.5))
    return (acc / total).astype(F32)


def bilinear_wrap_texel(x, cx, cy):
    """Wrapped bilinear sample of x (h, w) or (h, w, c) at continuous texel coords (cx, cy)
    (texel centres at integers)."""
    h, w = x.shape[:2]
    fx, fy = np.floor(cx), np.floor(cy)
    tx, ty = (cx - fx).astype(F32), (cy - fy).astype(F32)
    if x.ndim == 3:
        tx, ty = tx[..., None], ty[..., None]
    x0 = fx.astype(np.int64) % w
    y0 = fy.astype(np.int64) % h
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h
    a, b, c, d = x[y0, x0], x[y0, x1], x[y1, x0], x[y1, x1]
    top = a + (b - a) * tx
    bot = c + (d - c) * tx
    return (top + (bot - top) * ty).astype(F32)


def warp(ctx, inputs, params):
    tx = poly.type_of(ctx, "x", inputs["x"])
    x = poly.fetch(inputs["x"], tx)
    h, w = x.shape[:2]
    amount = F32(params["amount"])
    X, Y = np.meshgrid(np.arange(w, dtype=F32), np.arange(h, dtype=F32), indexing="xy")
    dx = np.zeros((h, w), F32)
    dy = np.zeros((h, w), F32)
    by = inputs.get("by")
    slope = inputs.get("by_slope")
    if by is not None:
        dx = dx + amount * by[..., 0].astype(F32)
        dy = dy + amount * by[..., 1].astype(F32)
    if slope is not None:
        g = slope.astype(F32)
        gx = (np.roll(g, -1, axis=1) - np.roll(g, 1, axis=1)) * F32(w * 0.5)
        gy = (np.roll(g, -1, axis=0) - np.roll(g, 1, axis=0)) * F32(h * 0.5)
        m = np.maximum(np.sqrt(gx * gx + gy * gy), F32(1.0)).astype(F32)
        dx = dx + amount * (gx / m)
        dy = dy + amount * (gy / m)
    if by is None and slope is None:
        s = rng.hash_seed(ctx.seed, params["seed"])
        f, o = int(params["freq"]), int(params["octaves"])
        dx = amount * warp_noise(s, w, h, f, o, 0)
        dy = amount * warp_noise(s, w, h, f, o, 1)
    out = bilinear_wrap_texel(x, (X + dx).astype(F32), (Y + dy).astype(F32))
    return {"out": poly.store(out, tx)}
