"""numpy reference for rub_off (patina/tex/wgsl/filter/rub_*.wgsl): a thin coat worn away by traffic, hands and weather.

1. field: how soon the coat goes at each texel: high spots of ``height`` first (``tops``, measured as in peel_off, whatever the unit), with ``id`` every
   stone with its own luck, patches of ``patch`` in which more or less of it is left (``patchy``), grain down to the texel. ``density`` moves the
   field up or down; near 0 the coat holds.
2. cut at a quantile: ``amount`` is the share that is worn away. The border of ``area`` is torn by noise of its own, and more where the coat is
   weak; there is no coat in a ``hole``.
3. out: a border one texel wide (the field's own slope is divided out), how thin the coat is, and the surface with the coat on it: it fills the
   hollows a little and thins out to nothing where it is worn.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.aggregate import grid
from patina.tex.reference.blur import blur_field
from patina.tex.reference.fractal import noise, smooth
from patina.tex.reference.histogram import levels_of
from patina.tex.reference.spatial import roll_get

F32, U32, ONE, HALF = np.float32, np.uint32, np.float32(1), np.float32(0.5)


def cells(texels: float, w: int) -> int:
    return int(min(max(round(w / max(float(texels), 1.0)), 2), 1024))


def rub_off(ctx, inputs, p):
    w, _ = ctx.size
    W, (U, V) = F32(w), grid(ctx.size)
    key, h = rng.hash_seed(ctx.seed, p["seed"]), np.asarray(inputs["height"], F32)
    area, hole, ident, density = (inputs.get(n) for n in ("area", "hole", "id", "density"))
    around = blur_field(h, max(0.7 * p["size"], 0.5))
    away = (h - around).astype(F32)
    top = away / (np.abs(away) + max(levels_of(np.abs(away), 0.7, 0.98)[0], F32(1e-6)))
    luck = F32(0)
    if ident is not None:
        i = np.asarray(ident, U32)
        luck = np.where(i > 0, rng.u01(rng.hash2(key, i, U32(7))) - HALF, F32(0))
    wide = noise(rng.hash_seed(key, 1), U, V, cells(p["patch"], w), W, 6, 0.62)
    fine = noise(rng.hash_seed(key, 2), U, V, cells(p["size"], w), W, 6, 0.75)
    f = F32(p["tops"]) * (F32(0.55) * top + F32(0.45) * luck) + F32(2.2) * F32(p["patchy"]) * wide + F32(0.45) * fine
    if density is not None:
        d = np.clip(np.asarray(density, F32), 0, 1)
        f = f + F32(1.6) * (d - ONE) - F32(1.5) * (ONE - smooth(0.0, 0.12, d))
    f = f.astype(F32)
    cut = levels_of(f, 1.0 - p["amount"], 1.0 - p["amount"])[0]
    m = cut - f if p["amount"] > 0 else np.ones_like(f)
    if p["amount"] >= 1:
        m = -np.ones_like(f)
    if area is not None:
        a = blur_field(np.asarray(area, F32), max(0.6 * p["edge"], 0.5)) - HALF
        torn = noise(rng.hash_seed(key, 3), U, V, cells(2.5 * p["edge"], w), W, 8, 0.72)
        m = np.minimum(m, F32(1.4) * a + np.clip(F32(1.7) * torn - F32(0.30) * (f - cut) * np.clip(ONE - F32(2) * a, 0, 1), F32(-0.62), F32(0.62)))
    if hole is not None:
        m = np.minimum(m, F32(0.35) - np.asarray(hole, F32))
    m = m.astype(F32)
    gx, gy = HALF * (roll_get(m, 0, 1) - roll_get(m, 0, -1)), HALF * (roll_get(m, 1, 0) - roll_get(m, -1, 0))
    coat = np.clip(m / np.clip(np.sqrt(gx * gx + gy * gy), F32(1e-4), HALF) + HALF, 0, 1)
    thin = ONE - smooth(0.0, 0.35, m)
    full = h + F32(0.2) * (around - h) + F32(p["thick"]) * (ONE - F32(0.6) * thin)
    return {"coat": coat.astype(F32), "thin": thin.astype(F32), "height": (h + (full - h) * coat).astype(F32)}
