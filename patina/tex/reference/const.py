"""numpy references for const_gray and const_color."""

from __future__ import annotations

import numpy as np

F32 = np.float32


def const_gray(ctx, inputs, params):
    w, h = ctx.size
    return {"out": np.full((h, w), params["value"], dtype=F32)}


def const_color(ctx, inputs, params):
    w, h = ctx.size
    r, g, b, _ = params["value"]
    return {"out": np.broadcast_to(np.array([r, g, b, 1.0], dtype=F32), (h, w, 4)).copy()}


def const_gray_range(params):
    v = float(np.float32(params["value"]))
    return {"out": (v, v)}


def const_color_range(params):
    v = [float(np.float32(c)) for c in params["value"]] + [1.0]
    return {"out": (min(v), max(v))}
