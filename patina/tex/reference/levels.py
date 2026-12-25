"""numpy reference for the levels node (patina/tex/wgsl/tone/levels.wgsl)."""

from __future__ import annotations

import numpy as np

from patina.tex.reference.poly import fetch, store, type_of

F32 = np.float32


def levels(ctx, inputs, params):
    """Gray or Color: each channel the same way (the output has the type of x)."""
    ft = type_of(ctx, "x", inputs["x"])
    x = fetch(inputs["x"], ft)
    in_lo, in_hi = F32(params["in_lo"]), F32(params["in_hi"])
    out_lo, out_hi = F32(params["out_lo"]), F32(params["out_hi"])
    d = max(in_hi - in_lo, F32(1e-6))
    t = np.clip((x - in_lo) / d, F32(0.0), F32(1.0))
    with np.errstate(divide="ignore"):
        c = np.where(t > 0, np.power(t, F32(1.0) / F32(params["gamma"])), F32(0.0)).astype(F32)
    return {"out": store((out_lo + (out_hi - out_lo) * c).astype(F32), ft)}


def levels_range(params):
    lo, hi = params["out_lo"], params["out_hi"]
    return {"out": (min(lo, hi), max(lo, hi))}
