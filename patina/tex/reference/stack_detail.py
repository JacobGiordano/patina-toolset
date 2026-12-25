"""numpy reference for stack_detail_normal (patina/tex/wgsl/stack/stack_detail_normal.wgsl).

n = normalize(-R (N gx + dx), -R (N gy + dy) / aspect, 1), DirectX (+y down), with (gx, gy) the per-texel
slope of normal_from_height, (dx, dy) the detail field in height units per tile width and per
tile height, and aspect the tile's height / its width.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference.normal_from_height import slope
from patina.tex.reference.spatial import F32


def stack_detail_normal(ctx, inputs, params):
    gx, gy = slope(inputs["height"])
    d = np.asarray(inputs["detail"], dtype=F32)
    n = F32(ctx.size[0])
    r = F32(params["relief"])
    vx = -r * (gx * n + d[..., 0])
    vy = -r * (gy * n + d[..., 1]) / F32(params.get("aspect", 1.0))
    vz = np.ones_like(vx)
    inv = F32(1.0) / np.sqrt(vx * vx + vy * vy + vz * vz)
    out = np.stack([vx * inv, vy * inv, vz * inv, np.zeros_like(vx)], axis=-1)
    return {"out": out.astype(F32)}
