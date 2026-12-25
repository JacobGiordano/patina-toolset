"""numpy reference for the rings node (patina/tex/wgsl/pattern/rings.wgsl)."""

from __future__ import annotations


from patina.tex.reference.waves import F32, edge_width, periodic_rho, wave_shape


def rings(ctx, inputs, params):
    w, h = ctx.size
    cx, cy = params["center"]
    rho = periodic_rho(w, h, cx, cy)
    f = F32(params["freq"])
    t = (f * rho - F32(params["phase"])).astype(F32)
    ew = edge_width(params["softness"], f / F32(w))
    return {"out": wave_shape(t, params["shape"], ew)}
