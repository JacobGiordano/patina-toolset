"""numpy reference for the blur-based nodes: sharpen, curvature, cavity.

They reuse the blur node's exact host maths (patina.tex.reference.blur.blur_field),
so the GPU passes and numpy see the same taps and decimation plan.

- sharpen: out = x + amount * (x - blur(x, radius)), optionally clamped to [0, 1].
- curvature: d = mean over i = 0, 1, 2 of (h - blur(h, radius / 2^i)) * 2^i (a
  multi-scale Laplacian: blur minus the field is about sigma^2 / 2 times the
  Laplacian). signed = clamp(0.5 + 0.5 * strength * d), convex = clamp(strength * d),
  concave = clamp(-strength * d). Convex (ridges, bumps) is positive.
- cavity: out = clamp(1 - strength * max(blur(h, radius) - h, 0)): 1 on open ground,
  darker where the texel lies below its surroundings.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference.blur import blur_field
from patina.tex.reference.spatial import F32, like_input

CURV_SCALES = 3


def curvature_sigmas(radius: float) -> list[float]:
    return [float(radius) / (2 ** i) for i in range(CURV_SCALES)]


def sharpen(ctx, inputs, params):
    x = np.asarray(inputs["x"], dtype=F32)
    b = blur_field(x, params["radius"])
    a = F32(params["amount"])
    out = x + a * (x - b)
    if params["clamp"]:
        out = np.clip(out, F32(0.0), F32(1.0))
    return {"out": like_input(ctx, "x", x, out)}


def curvature_d(h, radius):
    h = np.asarray(h, dtype=F32)
    b = [blur_field(h, s) for s in curvature_sigmas(radius)]
    # shader: ((h - b0) + (h - b1) * 2 + (h - b2) * 4) * (1 / 3)
    return (((h - b[0]) + (h - b[1]) * F32(2.0) + (h - b[2]) * F32(4.0)) * F32(1.0 / 3.0)).astype(F32)


def curvature(ctx, inputs, params):
    d = curvature_d(inputs["height"], params["radius"])
    k = F32(params["strength"]) * d
    one, zero = F32(1.0), F32(0.0)
    return {
        "convex": np.clip(k, zero, one).astype(F32),
        "concave": np.clip(-k, zero, one).astype(F32),
        "signed": np.clip(F32(0.5) + F32(0.5) * k, zero, one).astype(F32),
    }


def cavity(ctx, inputs, params):
    h = np.asarray(inputs["height"], dtype=F32)
    b = blur_field(h, params["radius"])
    c = np.maximum(b - h, F32(0.0))
    return {"out": np.clip(F32(1.0) - F32(params["strength"]) * c, F32(0.0), F32(1.0)).astype(F32)}
