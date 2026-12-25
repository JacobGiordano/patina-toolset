"""numpy reference for the perlin node (patina/tex/wgsl/noise/perlin.wgsl)."""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng

F32 = np.float32


def fade_quintic(t):
    return t * t * t * (t * (t * F32(6.0) - F32(15.0)) + F32(10.0))


def _lattice(n: int, freq: int, o=F32(0.0)):
    """Per-axis lattice index pair and fraction for texel centres (float32 like WGSL)."""
    x = np.arange(n, dtype=F32)
    u = ((x + F32(0.5)) * F32(freq) / F32(n) + F32(o)).astype(F32)
    iu = np.floor(u)
    fu = u - iu
    i0 = iu.astype(np.uint32) % np.uint32(freq)
    i1 = (i0 + np.uint32(1)) % np.uint32(freq)
    return i0, i1, fu


def _offset(s):
    """Per-stream sub-cell lattice shift, in cells (same as value_noise.lattice_offset)."""
    so = rng.hash_seed(s, 0x0FF5E7)
    return F32(rng.u01(rng.hash2(so, 0, 0))), F32(rng.u01(rng.hash2(so, 1, 0)))


def _grad(s, ix, iy):
    a = rng.u01(rng.hash2(s, ix, iy)) * F32(6.2831853)
    return np.cos(a).astype(F32), np.sin(a).astype(F32)


def perlin(ctx, inputs, params):
    w, h = ctx.size
    f = int(params["freq"])
    s = rng.hash_seed(ctx.seed, params["seed"])
    ox, oy = _offset(s)
    x0, x1, fx = _lattice(w, f, ox)
    y0, y1, fy = _lattice(h, f, oy)
    X0, Y0 = np.meshgrid(x0, y0, indexing="xy")
    X1, Y1 = np.meshgrid(x1, y1, indexing="xy")
    FX, FY = np.meshgrid(fx, fy, indexing="xy")
    one = F32(1.0)

    def corner(ix, iy, dx, dy):
        gx, gy = _grad(s, ix, iy)
        return gx * dx + gy * dy

    n00 = corner(X0, Y0, FX, FY)
    n10 = corner(X1, Y0, FX - one, FY)
    n01 = corner(X0, Y1, FX, FY - one)
    n11 = corner(X1, Y1, FX - one, FY - one)
    sx = fade_quintic(FX)
    sy = fade_quintic(FY)
    top = n00 + (n10 - n00) * sx
    bot = n01 + (n11 - n01) * sx
    n = top + (bot - top) * sy
    return {"out": (F32(0.5) + n * F32(0.70710678)).astype(F32)}
