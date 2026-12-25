"""numpy reference for fbm (patina/tex/wgsl/noise/fbm.wgsl).

Octave k has freq * 2^k cells per tile (lacunarity 2, so every octave tiles),
amplitude gain^k and its own random stream ``s_k = hash_seed(s, k)`` (octave 0
uses ``s`` itself). Each octave is the basis node's own maths:

- perlin: the ``perlin`` node's maths, n = 2 * perlin - 1 in [-1, 1].
- value: lattice value noise with the cubic Hermite fade (cheaper than the
  value_noise node's B-spline; on the tilted lattice its flat spots do not
  line up into squares), n = 2 * v - 1.

perlin and value octaves are evaluated on a tilted lattice (``tilted_coords``:
integer matrix [[2, 1], [-1, 2]], its transpose on odd octaves, so about
+-27 degrees). Lattice noises have features aligned with their lattice axes;
with the octave lattices parallel to the tile edges, a low octave's aligned
blobs and zero lines read as straight bars and glyphs (worst in ridged mode).
The integer matrix keeps every octave periodic over the tile; lattice points
are hashed by their class modulo the period lattice (``tilted_key``), so no
point repeats inside the tile. The matrix scale is sqrt 5, so an octave at
fk has about 2.24 fk cells across the tile.
Every octave has its own ``lattice_offset(s_k)``, so octave lattices never
line up.
- worley: the ``worley`` node's f1 (jitter 1, euclid), n = 2 * min(f1, 1) - 1.

With octaves=1, mode "fbm" with basis worley equals worley.f1 (clamped to 1)
at (freq, seed); perlin and value equal their nodes' maths on the tilted lattice.

Band limit: an octave keeps full weight down to 2 texels per cell, half at
1 texel, none below 2/3 texel (weight clamp(1.5 - cells_per_texel, 0, 1),
cells counted on the tilted lattice for perlin and value); octave 0 always counts. A
faded octave contributes what a box filter would leave of it: about 0 for
the centred mode fbm (the sum is divided by the amplitudes of all octaves,
used or not), and its mean for the other modes (their sum is divided by the
weights of the octaves used, which keeps the level). Either way the output
stays inside [0, 1] and looks the same at 512 and 4K.

Modes, per octave with amplitude a = gain^k and band weight w:
- fbm:        acc += a w n;                    out = 0.5 + 0.5 acc / sum(a)
- turbulence: acc += a w |n|;                  out = acc / A
- billow:     t = |n|; acc += a w t (2 - t);   out = acc / A
- ridged:     r = (1 - |n|)^2 * rw; acc += a w r; rw = clamp(2 r, 0, 1) (Musgrave
              weighting: detail sits on the ridges); out = acc / A
with A = sum of a w over the octaves used.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.value_noise import (
    fade_cubic, fade_quintic, lattice_coord, lattice_offset)

F32 = np.float32
U32 = np.uint32

BASES = ("perlin", "value", "worley")
MODES = ("fbm", "ridged", "billow", "turbulence")


def perlin_at(s, U, V, f: int):
    """The perlin node's noise (before 0.5 + n / sqrt 2) at lattice coords U, V >= 0."""
    iu, iv = np.floor(U), np.floor(V)
    fx, fy = (U - iu).astype(F32), (V - iv).astype(F32)
    x0 = iu.astype(U32) % U32(f)
    y0 = iv.astype(U32) % U32(f)
    x1 = (x0 + U32(1)) % U32(f)
    y1 = (y0 + U32(1)) % U32(f)
    one = F32(1.0)

    def corner(ix, iy, dx, dy):
        a = rng.u01(rng.hash2(s, ix, iy)) * F32(6.2831853)
        return np.cos(a).astype(F32) * dx + np.sin(a).astype(F32) * dy

    n00 = corner(x0, y0, fx, fy)
    n10 = corner(x1, y0, fx - one, fy)
    n01 = corner(x0, y1, fx, fy - one)
    n11 = corner(x1, y1, fx - one, fy - one)
    sx, sy = fade_quintic(fx), fade_quintic(fy)
    top = n00 + (n10 - n00) * sx
    bot = n01 + (n11 - n01) * sx
    return (top + (bot - top) * sy).astype(F32)


SQRT5 = F32(2.236068)  # scale of the tilted lattice (integer matrix [[2, 1], [-1, 2]])


def octave_weight(k: int, fk: int, n: int, density=F32(1.0)):
    """Band-limit weight of octave k with fk * density cells over n texels."""
    if k == 0:
        return F32(1.0)
    c = F32(fk) * F32(density) / F32(n)
    return F32(np.clip(F32(1.5) - c, F32(0.0), F32(1.0)))


def tilted_coords(k: int, w: int, h: int, fk: int, ox, oy):
    """Lattice coords of a tilted octave: (A, B) = M (u, v) + offset, M = [[2, 1], [-1, 2]] for
    even k and its transpose for odd k (about 27 degrees, alternating). Shifting (u, v) by a whole
    tile (fk lattice units) moves (A, B) by an integer vector of the period lattice
    L = fk * M (Z^2); lattice points are hashed by their class modulo L (``tilted_key``), so the
    octave tiles and has 5 fk^2 distinct lattice points per tile (no repeats inside the tile)."""
    U, V = np.meshgrid(lattice_coord(w, fk, 0.0), lattice_coord(h, fk, 0.0), indexing="xy")
    f = F32(fk)
    two = F32(2.0)
    if k % 2 == 0:
        A = (two * U + V) + ox
        B = ((two * V - U) + f) + oy
    else:
        A = ((two * U - V) + f) + ox
        B = (U + two * V) + oy
    return A.astype(F32), B.astype(F32)


def _floordiv(q, d):
    return np.floor_divide(q, d)


def tilted_key(i, j, fk: int, k: int):
    """Canonical representative of integer lattice point (i, j) modulo L, as uint32 pair."""
    d = 5 * fk
    i = np.asarray(i, np.int64)
    j = np.asarray(j, np.int64)
    if k % 2 == 0:   # L columns fk * (2, -1), fk * (1, 2)
        a = _floordiv(2 * i - j, d)
        b = _floordiv(i + 2 * j, d)
        i2 = i - a * 2 * fk - b * fk
        j2 = j + a * fk - b * 2 * fk
    else:            # L columns fk * (2, 1), fk * (-1, 2)
        a = _floordiv(2 * i + j, d)
        b = _floordiv(2 * j - i, d)
        i2 = i - a * 2 * fk + b * fk
        j2 = j - a * fk - b * 2 * fk
    return i2.astype(np.uint32), j2.astype(np.uint32)


def _corners(A, B, fk, k):
    ia, ib = np.floor(A), np.floor(B)
    fx, fy = (A - ia).astype(F32), (B - ib).astype(F32)
    ia, ib = ia.astype(np.int64), ib.astype(np.int64)
    keys = [tilted_key(ia + dx, ib + dy, fk, k) for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))]
    return fx, fy, keys


def perlin_tilted(s, A, B, fk: int, k: int):
    """perlin_at on the tilted lattice of octave k (corners hashed by tilted_key)."""
    fx, fy, keys = _corners(A, B, fk, k)
    one = F32(1.0)

    def corner(key, dx, dy):
        a = rng.u01(rng.hash2(s, key[0], key[1])) * F32(6.2831853)
        return np.cos(a).astype(F32) * dx + np.sin(a).astype(F32) * dy

    n00 = corner(keys[0], fx, fy)
    n10 = corner(keys[1], fx - one, fy)
    n01 = corner(keys[2], fx, fy - one)
    n11 = corner(keys[3], fx - one, fy - one)
    sx, sy = fade_quintic(fx), fade_quintic(fy)
    top = n00 + (n10 - n00) * sx
    bot = n01 + (n11 - n01) * sx
    return (top + (bot - top) * sy).astype(F32)


def value_tilted(s, A, B, fk: int, k: int):
    """Smooth (cubic) value noise on the tilted lattice of octave k."""
    fx, fy, keys = _corners(A, B, fk, k)
    tx, ty = fade_cubic(fx), fade_cubic(fy)
    v00, v10, v01, v11 = (rng.u01(rng.hash2(s, key[0], key[1])) for key in keys)
    top = v00 + (v10 - v00) * tx
    bot = v01 + (v11 - v01) * tx
    return (top + (bot - top) * ty).astype(F32)


def basis_tilted(basis: str) -> bool:
    return basis in ("perlin", "value")


def basis_octave(basis: str, sk, k: int, w: int, h: int, fk: int):
    """Signed basis noise n in [-1, 1] for one octave over a w x h tile."""
    ox, oy = lattice_offset(sk)
    if basis_tilted(basis):
        A, B = tilted_coords(k, w, h, fk, ox, oy)
        if basis == "perlin":
            p = F32(0.5) + perlin_tilted(sk, A, B, fk, k) * F32(0.70710678)
            return (F32(2.0) * p - F32(1.0)).astype(F32)
        return (F32(2.0) * value_tilted(sk, A, B, fk, k) - F32(1.0)).astype(F32)
    U, V = np.meshgrid(lattice_coord(w, fk, ox), lattice_coord(h, fk, oy), indexing="xy")
    from patina.tex.reference.worley import worley_at           # here: worley itself needs fractal, which needs this module
    f1, _, _ = worley_at(sk, U, V, fk, F32(1.0), "euclid")
    return (F32(2.0) * np.minimum(f1, F32(1.0)) - F32(1.0)).astype(F32)


def fbm_sum(s, w: int, h: int, basis: str, freq: int, octaves: int, gain, mode: str):
    gain = F32(gain)
    acc = np.zeros((h, w), F32)
    rw = np.ones((h, w), F32)
    total = F32(0.0)
    full = F32(0.0)
    a = F32(1.0)
    n_tex = min(w, h)
    for k in range(octaves):
        fk = freq << k
        wk = octave_weight(k, fk, n_tex, SQRT5 if basis_tilted(basis) else F32(1.0))
        if wk > 0:
            sk = s if k == 0 else rng.hash_seed(s, k)
            n = basis_octave(basis, sk, k, w, h, fk)
            aw = F32(a * wk)
            if mode == "fbm":
                acc = acc + aw * n
            elif mode == "turbulence":
                acc = acc + aw * np.abs(n)
            elif mode == "billow":
                t = np.abs(n)
                acc = acc + aw * (t * (F32(2.0) - t))
            else:
                r = F32(1.0) - np.abs(n)
                r = r * r * rw
                acc = acc + aw * r
                rw = np.clip(r * F32(2.0), F32(0.0), F32(1.0))
            acc = acc.astype(F32)
            total = F32(total + aw)
        full = F32(full + a)
        a = F32(a * gain)
    if mode == "fbm":
        return (F32(0.5) + F32(0.5) * (acc / full)).astype(F32)
    return (acc / total).astype(F32)


def fbm(ctx, inputs, params):
    w, h = ctx.size
    s = rng.hash_seed(ctx.seed, params["seed"])
    out = fbm_sum(s, w, h, params["basis"], int(params["freq"]), int(params["octaves"]),
                  params["gain"], params["mode"])
    return {"out": out}
