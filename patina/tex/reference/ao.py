"""numpy reference for ao: horizon-search ambient occlusion of a height field.

8 directions out to `radius` texels. For each
direction the steepest rise tan(t) = (h(p + o) - h(p)) * relief * N / |o| over
the steps is kept (0 if nothing rises). What lies below that horizon is hidden: sin(t)^2 of
the light an evenly cloudy sky sends to level ground. ao = 1 - mean over directions.
The steps are one texel apart close by, where thin grooves are, and grow with distance.
On a tile that is not square (aspect = its height / its width) the steps down cover
fewer texels, so that every direction reaches equally far on the surface.
A flat field gives exactly 1.
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference.spatial import F32, sample_off

DIRECTIONS = 8
GROWTH = 1.15


def ao_steps(radius: float) -> list[float]:
    """Distances (texels) up to radius: each a texel or 15 % further than the last, whichever is more."""
    t, out = 1.0, []
    while t < radius:
        out.append(t)
        t = max(t + 1.0, t * GROWTH)
    return out + [radius]


def ao_table(radius: float, aspect: float = 1.0) -> np.ndarray:
    """(DIRECTIONS * steps, 4) float32 rows (ox, oy, distance, 0) in texels."""
    rows = []
    steps = ao_steps(max(float(radius), 1e-3))
    for d in range(DIRECTIONS):
        a = 2.0 * math.pi * d / DIRECTIONS
        c, s = math.cos(a), math.sin(a)
        for t in steps:
            rows.append((c * t, s * t / aspect, t, 0.0))
    return np.asarray(rows, dtype=F32)


def ao(ctx, inputs, params):
    h = np.asarray(inputs["height"], dtype=F32)
    tab = ao_table(params["radius"], params.get("aspect", 1.0))
    hs = F32(params["relief"]) * F32(ctx.size[0])
    occ = np.zeros_like(h)
    for ray in np.split(tab, DIRECTIONS):
        mt = np.zeros_like(h)
        for ox, oy, dist, _ in ray:
            s = sample_off(h, oy, ox)
            mt = np.maximum(mt, (s - h) * hs / dist)
        occ = occ + mt * mt / (F32(1.0) + mt * mt)
    return {"out": (F32(1.0) - occ / F32(DIRECTIONS)).astype(F32)}
