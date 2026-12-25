"""numpy reference for the interference node (patina/tex/wgsl/pattern/interference.wgsl)."""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.waves import F32, TWO_PI, frac, periodic_rho, plane_phase


def source(s, i):
    """(x, y, phase, angle) of source i in tile units / cycles / radians."""
    x = rng.u01(rng.hash2(s, i, 0))
    y = rng.u01(rng.hash2(s, i, 1))
    ph = rng.u01(rng.hash2(s, i, 2))
    an = rng.u01(rng.hash2(s, i, 3)) * TWO_PI
    return F32(x), F32(y), F32(ph), F32(an)


def interference(ctx, inputs, params):
    w, h = ctx.size
    n = int(params["sources"])
    f = F32(params["freq"])
    s = rng.hash_seed(ctx.seed, params["seed"])
    acc = np.zeros((h, w), dtype=F32)
    for i in range(n):
        x, y, ph, an = source(s, i)
        if params["mode"] == "radial":
            t = (f * periodic_rho(w, h, x, y) + ph).astype(F32)
        else:
            kx = int(np.rint(f * np.cos(an).astype(F32)))
            ky = int(np.rint(f * np.sin(an).astype(F32)))
            if kx == 0 and ky == 0:
                kx = 1
            t = (plane_phase(kx, ky, w, h) + ph).astype(F32)
        acc = (acc + np.cos(TWO_PI * frac(t))).astype(F32)
    return {"out": (F32(0.5) + F32(0.5) * acc / F32(n)).astype(F32)}
