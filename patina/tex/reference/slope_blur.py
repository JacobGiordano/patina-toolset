"""numpy reference for slope_blur: blur x along the slope of a second field.

1. grad = central difference of `slope` in tile units (+x right, +y down):
   g = (s(x+1) - s(x-1)) * 0.5 * N.
2. From each texel, take `samples` steps of intensity / samples texels in a straight
   line along dir = g / max(|g|, 1), g read at the texel itself (the unit uphill
   direction; slopes under one height unit per tile width move proportionally less,
   flat areas not at all), reading x bilinearly after each step. Negative intensity
   walks downhill. (A curved path that re-reads g after each step was tried first: on
   rough slope fields it is chaotic, so the GPU and any reference drift apart.)
3. Combine x at the start and every step: average, min or max.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference.spatial import F32, like_input, roll_get, sample_off


def slope_grad(slope: np.ndarray, n: int) -> np.ndarray:
    s = np.asarray(slope, dtype=F32)
    half_n = F32(0.5) * F32(n)
    gx = (roll_get(s, 0, 1) - roll_get(s, 0, -1)) * half_n
    gy = (roll_get(s, 1, 0) - roll_get(s, -1, 0)) * half_n
    return np.stack([gx, gy], axis=-1).astype(F32)


def slope_blur(ctx, inputs, params):
    x = np.asarray(inputs["x"], dtype=F32)
    g = slope_grad(inputs["slope"], ctx.size[0])
    samples = int(params["samples"])
    step = F32(params["intensity"]) / F32(samples)
    mode = params["mode"]
    h, w = x.shape[:2]
    m = np.sqrt(g[..., 0] * g[..., 0] + g[..., 1] * g[..., 1])
    inv = F32(1.0) / np.maximum(m, F32(1.0))
    dx = (g[..., 0] * inv * step).astype(F32)
    dy = (g[..., 1] * inv * step).astype(F32)
    acc = x.copy()
    for i in range(1, samples + 1):
        v = sample_off(x, dy * F32(i), dx * F32(i))
        if mode == "min":
            acc = np.minimum(acc, v)
        elif mode == "max":
            acc = np.maximum(acc, v)
        else:
            acc = acc + v
    if mode == "average":
        acc = acc * F32(1.0 / (samples + 1))
    return {"out": like_input(ctx, "x", x, acc)}
