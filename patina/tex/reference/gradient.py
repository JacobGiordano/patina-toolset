"""numpy reference for the gradient node (patina/tex/wgsl/shape/gradient.wgsl)."""

from __future__ import annotations

import numpy as np

from patina.tex.reference.waves import F32, frac, periodic_rho, plane_phase


def gradient(ctx, inputs, params):
    w, h = ctx.size
    if params["mode"] == "linear":
        kx, ky = params["freq"]
        t = (plane_phase(int(kx), int(ky), w, h) + F32(params["phase"])).astype(F32)
        out = F32(1.0) - F32(2.0) * np.abs(frac(t + F32(0.25)) - F32(0.5))
    else:
        cx, cy = params["center"]
        rho = periodic_rho(w, h, cx, cy)
        r = F32(params["radius"]) / F32(w)          # radius arrives in texels
        out = F32(1.0) - np.clip(rho / r, F32(0.0), F32(1.0))
    return {"out": out.astype(F32)}
