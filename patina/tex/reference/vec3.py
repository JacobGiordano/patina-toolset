"""numpy references for split_vec3 and vec3 (patina/tex/wgsl/math/split_vec3.wgsl, vec3.wgsl)."""

import numpy as np

F32 = np.float32


def split_vec3(ctx, inputs, params):
    v = inputs["v"].astype(F32)
    return {"x": v[..., 0].copy(), "y": v[..., 1].copy(), "z": v[..., 2].copy()}


def vec3(ctx, inputs, params):
    x = inputs["x"].astype(F32)
    out = np.zeros(x.shape + (4,), dtype=F32)   # Vec3 is stored as RGBA, W = 0
    out[..., 0], out[..., 1], out[..., 2] = x, inputs["y"], inputs["z"]
    return {"out": out}
