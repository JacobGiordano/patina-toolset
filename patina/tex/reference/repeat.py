"""numpy reference for repeat: the input tiled count x count times (box-filtered)."""

from __future__ import annotations

import numpy as np

from patina.tex.reference.spatial import F32, like_input


def repeat(ctx, inputs, params):
    x = np.asarray(inputs["x"], dtype=F32)
    n = int(params["count"])
    h, w = x.shape[:2]
    ys = np.arange(h) * n
    xs = np.arange(w) * n
    acc = np.zeros_like(x)
    for j in range(n):          # same order as the shader: rows outer, columns inner
        for i in range(n):
            acc += x[((ys + j) % h)[:, None], ((xs + i) % w)[None, :]]
    return {"out": like_input(ctx, "x", x, acc * F32(1.0 / (n * n)))}
