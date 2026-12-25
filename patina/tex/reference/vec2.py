"""numpy references for split_vec2 and vec2 (patina/tex/wgsl/math/split_vec2.wgsl, vec2.wgsl)."""

import numpy as np

F32 = np.float32


def split_vec2(ctx, inputs, params):
    v = inputs["v"].astype(F32)
    return {"x": v[..., 0].copy(), "y": v[..., 1].copy()}


def vec2(ctx, inputs, params):
    x = inputs["x"].astype(F32)
    out = np.zeros(x.shape + (2,), dtype=F32)
    out[..., 0], out[..., 1] = x, inputs["y"]
    return {"out": out}
