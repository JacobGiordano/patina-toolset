"""numpy reference for offset: wrapped shift by a fraction of the tile (bilinear)."""

from __future__ import annotations

from patina.tex.reference.spatial import F32, like_input, sample_off


def offset(ctx, inputs, params):
    sx, sy = params["shift"]
    # shader: o = -params.shift * vec2<f32>(ctx.size)
    ox = -F32(sx) * F32(ctx.size[0])
    oy = -F32(sy) * F32(ctx.size[1])
    return {"out": like_input(ctx, "x", inputs["x"], sample_off(inputs["x"], oy, ox))}
