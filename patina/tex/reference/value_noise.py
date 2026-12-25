"""numpy reference for value_noise (patina/tex/wgsl/noise/value_noise.wgsl).

Also holds the lattice helpers the other noise references share (fbm,
aniso_noise, warp import them), so every node and its reference use the same
maths:

- ``lattice_offset(s)``: a per-stream sub-cell shift of the lattice, in cells.
  It keeps the noise periodic (the shift is the same everywhere) but moves the
  lattice lines off the tile border, so the border is not a special place
  (no kinks of linear interpolation along it, no aligned octave lattices).
- ``lattice_coord(n, f, o)``: texel centres to lattice coordinates, internals 3.2.
- ``value_at(s, u, v, fx, fy, interp)``: periodic value noise at lattice
  coordinates (u, v), periods fx and fy cells.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng

F32 = np.float32
U32 = np.uint32

OFFSET_STREAM = 0x0FF5E7  # hash_seed(s, OFFSET_STREAM) feeds lattice_offset

# Why the generic seam check is replaced by tests/test_noise_nodes.py for lattice noises.
PHASE_SEAM_REASON = (
    "the generic seam check compares the border step with the mean step over all lattice phases; "
    "this noise's slope depends on the phase inside a cell (smooth and quintic value noise are flat "
    "on lattice lines and up to 1.9x steeper mid-cell; linear has creases on them) and the random lattice offset puts "
    "the border at any phase, so it fails on periodic output. tests/test_noise_nodes.py checks the "
    "border against steps at the same lattice phase instead")


INTERPS = ("smooth", "linear", "quintic")  # value_noise's interp choices, in Enum order


def fade_cubic(t):
    return t * t * (F32(3.0) - F32(2.0) * t)


def fade_quintic(t):
    return t * t * t * (t * (t * F32(6.0) - F32(15.0)) + F32(10.0))


def lattice_offset(s):
    """(ox, oy) in [0, 1) cells for stream s."""
    so = rng.hash_seed(s, OFFSET_STREAM)
    return F32(rng.u01(rng.hash2(so, 0, 0))), F32(rng.u01(rng.hash2(so, 1, 0)))


def lattice_coord(n: int, f: int, o):
    """Lattice coordinate of each texel centre along one axis: (x + 0.5) * f / n + o."""
    x = np.arange(n, dtype=F32)
    return ((x + F32(0.5)) * F32(f) / F32(n) + F32(o)).astype(F32)


def _split(u, f):
    iu = np.floor(u)
    fu = (u - iu).astype(F32)
    i0 = iu.astype(U32) % U32(f)
    i1 = (i0 + U32(1)) % U32(f)
    return i0, i1, fu


def bspline_weights(t):
    """Uniform cubic B-spline weights for taps -1, 0, 1, 2 at fraction t (sum 1, all >= 0)."""
    sixth = F32(1.0 / 6.0)
    t2 = t * t
    t3 = t2 * t
    u = F32(1.0) - t
    w0 = u * u * u * sixth
    w1 = (F32(3.0) * t3 - F32(6.0) * t2 + F32(4.0)) * sixth
    w2 = ((F32(-3.0) * t3 + F32(3.0) * t2) + (F32(3.0) * t + F32(1.0))) * sixth
    w3 = t3 * sixth
    return [w.astype(F32) for w in (w0, w1, w2, w3)]


def _bspline(s, U, V, fx: int, fy: int):
    iu, iv = np.floor(U), np.floor(V)
    wx = bspline_weights((U - iu).astype(F32))
    wy = bspline_weights((V - iv).astype(F32))
    x0 = iu.astype(np.int64)
    y0 = iv.astype(np.int64)
    acc = None
    for j in range(4):
        yj = ((y0 + (j - 1)) % fy).astype(U32)
        row = None
        for i in range(4):
            xi = ((x0 + (i - 1)) % fx).astype(U32)
            term = wx[i] * rng.u01(rng.hash2(s, xi, yj))
            row = term if row is None else (row + term).astype(F32)
        term = wy[j] * row
        acc = term if acc is None else (acc + term).astype(F32)
    return acc.astype(F32)


def value_at(s, U, V, fx: int, fy: int, interp: str = "smooth"):
    """Value noise at lattice coords U, V (arrays of equal shape, >= 0).

    interp: "smooth" = uniform cubic B-spline over the 4 x 4 nearest lattice values (C2, no
    flat spots at the lattice points, slightly lower contrast); "linear"; "quintic" (bilinear
    with the quintic fade: flat plateaus at the lattice points)."""
    if interp == "smooth":
        return _bspline(s, U, V, fx, fy)
    x0, x1, tx = _split(U, fx)
    y0, y1, ty = _split(V, fy)
    if interp == "quintic":
        tx, ty = fade_quintic(tx), fade_quintic(ty)
    v00 = rng.u01(rng.hash2(s, x0, y0))
    v10 = rng.u01(rng.hash2(s, x1, y0))
    v01 = rng.u01(rng.hash2(s, x0, y1))
    v11 = rng.u01(rng.hash2(s, x1, y1))
    top = v00 + (v10 - v00) * tx
    bot = v01 + (v11 - v01) * tx
    return (top + (bot - top) * ty).astype(F32)


def value_field(s, w: int, h: int, fx: int, fy: int, interp: str = "smooth"):
    """Value noise for a whole w x h tile, with the lattice offset of stream s."""
    ox, oy = lattice_offset(s)
    U, V = np.meshgrid(lattice_coord(w, fx, ox), lattice_coord(h, fy, oy), indexing="xy")
    return value_at(s, U, V, fx, fy, interp)


def value_noise(ctx, inputs, params):
    w, h = ctx.size
    f = int(params["freq"])
    s = rng.hash_seed(ctx.seed, params["seed"])
    return {"out": value_field(s, w, h, f, f, params["interp"])}
