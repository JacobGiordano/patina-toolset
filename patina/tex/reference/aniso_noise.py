"""numpy reference for aniso_noise (patina/tex/wgsl/noise/aniso_noise.wgsl).

Streaks: sy rows per tile (down), each row a smooth 1D value noise with sx
cells across the tile, rows blended with the quintic fade. Every row has its
own random phase along x (in cells), so the rows do not all pass their
lattice points at the same columns (plain stretched value noise would show
vertical bands of higher and lower contrast there). Rows use the stream's
lattice offset along y.

Octaves double both counts. Octave k uses stream ``s_k`` (``s`` for k = 0,
else ``hash_seed(s, k)``), amplitude gain^k and the fbm band-limit weight on
the finer axis (full weight down to 2 texels per cell, half at 1, none below 2/3; octave 0 always
counts; a faded octave contributes 0, what a box filter leaves of it).
Output 0.5 + sum(a w (v - 0.5)) / sum(a), in [0, 1].
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.value_noise import fade_quintic, lattice_coord, lattice_offset

F32 = np.float32
U32 = np.uint32

PHASE_STREAM = 0xA150  # hash_seed(s_k, PHASE_STREAM) feeds the per-row phases


def aniso_weight(k: int, fx: int, fy: int, w: int, h: int):
    if k == 0:
        return F32(1.0)
    c = max(F32(fx) / F32(w), F32(fy) / F32(h))
    return F32(np.clip(F32(1.5) - c, F32(0.0), F32(1.0)))


def _row(sk, sp, U, j, fx: int):
    """1D smooth value noise along x on lattice row j (array of row indices)."""
    u = (U + rng.u01(rng.hash2(sp, j, 0))).astype(F32)
    iu = np.floor(u)
    t = fade_quintic((u - iu).astype(F32))
    i0 = iu.astype(U32) % U32(fx)
    i1 = (i0 + U32(1)) % U32(fx)
    v0 = rng.u01(rng.hash2(sk, i0, j))
    v1 = rng.u01(rng.hash2(sk, i1, j))
    return (v0 + (v1 - v0) * t).astype(F32)


def streaks_at(sk, U, V, fx: int, fy: int):
    """Streak noise in [0, 1] at lattice coords U (no offset), V (with offset)."""
    sp = rng.hash_seed(sk, PHASE_STREAM)
    iv = np.floor(V)
    ty = fade_quintic((V - iv).astype(F32))
    j0 = iv.astype(U32) % U32(fy)
    j1 = (j0 + U32(1)) % U32(fy)
    r0 = _row(sk, sp, U, j0, fx)
    r1 = _row(sk, sp, U, j1, fx)
    return (r0 + (r1 - r0) * ty).astype(F32)


def aniso_noise(ctx, inputs, params):
    w, h = ctx.size
    sx, sy = (int(v) for v in params["scale"])
    gain = F32(params["gain"])
    s = rng.hash_seed(ctx.seed, params["seed"])
    acc = np.zeros((h, w), F32)
    total = F32(0.0)
    a = F32(1.0)
    for k in range(int(params["octaves"])):
        fx, fy = sx << k, sy << k
        wk = aniso_weight(k, fx, fy, w, h)
        if wk > 0:
            sk = s if k == 0 else rng.hash_seed(s, k)
            _, oy = lattice_offset(sk)
            U, V = np.meshgrid(lattice_coord(w, fx, 0.0), lattice_coord(h, fy, oy), indexing="xy")
            v = streaks_at(sk, U, V, fx, fy)
            aw = F32(a * wk)
            acc = (acc + aw * (v - F32(0.5))).astype(F32)
        total = F32(total + a)
        a = F32(a * gain)
    return {"out": (F32(0.5) + acc / total).astype(F32)}
