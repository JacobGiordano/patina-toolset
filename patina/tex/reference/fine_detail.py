"""numpy reference for fine_detail (patina/tex/wgsl/noise/fine_detail.wgsl): the close-up detail of a surface.

Measured on 8K scans (brick, mortar): in every octave of size, from about a hand's width down to two pixels, the brightness
varies by about the same amount (0.6-0.9 % of white) and the relief is about equally steep (1.2 degrees per axis on brick).
fbm with its usual gain of 0.5 halves the contrast with every octave.

- tone, tint: gradient noise octaves of equal weight, from ``size`` down to the texel (``pink``).
- height: octaves of halving weight: equally steep at every size. Pits and cracks are cut into it.
- specks: single grains on two fine lattices, pale (output) and dark (in tone only).
  Grains finer than a texel count as much less as they are smaller, and their mean stays.
- pits, cracks, bumps: patina/tex/reference/detail.py.
- patchy: a few large torn patches per tile (one field for the whole surface, over all pieces) in which marks gather and the
  contrast rises; between them the surface is calm.
With id, every piece has its own noise, and by ``vary`` its own strength of it: some calm, a few busy.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.detail import bumps, hairline, holes, pink
from patina.tex.reference.fractal import noise

F32 = np.float32
U32 = np.uint32


def grains(key, U, V, n, share, W):
    """Mask of single grains; cells finer than a texel: a texel shows the mean of several, so its part of one is that much smaller."""
    single = F32(min(float(W) / n, 1.0))
    return (single * holes(key, U, V, n, share, W)[1] + (F32(1) - single) * GRAIN_COVER * np.clip(share, 0, 1)).astype(F32)


def fine_detail(ctx, inputs, p):
    w, h = ctx.size
    W = F32(w)
    one, half = F32(1), F32(0.5)
    U, V = np.meshgrid(((np.arange(w, dtype=F32) + half) / W).astype(F32),
                       ((np.arange(h, dtype=F32) + half) / F32(h)).astype(F32))
    s = rng.hash_seed(ctx.seed, p["seed"])
    ident = inputs.get("id")
    key = s if ident is None else rng.hash_seed(rng.hash_seed(s, 9), np.asarray(ident, U32))
    k = [one] * 3                                               # how strong tone, tint and grains are on this piece
    if ident is not None:
        us = [rng.u01(rng.hash2(key, U32(c), U32(77))) for c in (21, 22, 23)]
        k = [(one + F32(p["vary"]) * (F32(0.25) + F32(2.25) * u * u - one)).astype(F32) for u in us]
    where = noise(rng.hash_seed(s, 31), U, V, 3, W, 8, 0.62) / PATCH_SPREAD
    t = F32(1.2) * F32(p["patchy"])
    gather = np.minimum(np.exp(t * where - half * t * t), F32(4)).astype(F32)                      # mean 1
    lively = one + F32(p["patchy"]) * (np.clip(F32(0.4) + F32(0.6) * gather, 0, F32(1.8)) - one)
    size = F32(p["size"]) / W
    f = int(np.floor(one / size + half))
    q = F32(p["specks"]) * k[2]
    tone, tint = pink(rng.hash_seed(key, 1), U, V, f, W), pink(rng.hash_seed(key, 2), U, V, f, W)
    many = np.clip(one + F32(2.5) * noise(rng.hash_seed(key, 3), U, V, f, W, 3, 0.6), 0, 2).astype(F32) * gather
    g1, g2, k1 = (grains(rng.hash_seed(key, c), U, V, min(f * m, 8192), F32(share) * q * many, W) for c, m, share in ((4, 24, 0.10), (5, 60, 0.25), (6, 32, 0.12)))
    d1, m1 = holes(rng.hash_seed(key, 7), U, V, f * 4, F32(0.45) * F32(p["pits"]) * k[2] * many, W)
    d2, m2 = holes(rng.hash_seed(key, 8), U, V, f * 14, F32(0.8) * F32(p["pits"]) * k[2] * many, W)
    crack = hairline(rng.hash_seed(key, 10), U, V, max(int(np.floor(F32(0.4) * F32(f) + half)), 1), F32(p["cracks"]),
                     F32(0.02) * size * W, W)
    b1, n1 = bumps(rng.hash_seed(key, 12), U, V, f * 4, F32(0.5) * F32(p["bumps"]) * k[2] * many, W)
    b2, n2 = bumps(rng.hash_seed(key, 13), U, V, f * 10, F32(0.6) * F32(p["bumps"]) * k[2] * many, W)
    speck = np.maximum(g1, g2)
    height = F32(0.75) + F32(0.7) * noise(rng.hash_seed(key, 11), U, V, f, W, 13, 0.57) - F32(1.2) * d1 - F32(0.35) * d2 - F32(0.30) * crack
    return {"tone": np.clip(half + TONE * k[0] * lively * tone + F32(0.30) * speck - F32(0.22) * k1, 0, 1).astype(F32),
            "tint": np.clip(half + TONE * k[1] * tint, 0, 1).astype(F32),
            "height": np.clip(height + F32(0.03) * speck + F32(0.8) * b1 + F32(0.32) * b2, 0, 1).astype(F32),
            "specks": speck, "pits": np.maximum(m1, m2), "cracks": crack, "bumps": np.maximum(n1, n2).astype(F32)}


TONE = F32(0.20)
PATCH_SPREAD = F32(0.099)          # of the noise the patches are made of
GRAIN_COVER = F32(0.112)           # mean of the mask of holes() at share 1
