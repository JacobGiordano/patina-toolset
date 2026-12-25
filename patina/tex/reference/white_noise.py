"""numpy reference for white_noise (patina/tex/wgsl/noise/white_noise.wgsl)."""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng

F32 = np.float32
U32 = np.uint32


def _cell(n: int, cells: int):
    x = np.arange(n, dtype=F32)
    u = (x + F32(0.5)) * F32(cells) / F32(n)
    return np.floor(u).astype(U32) % U32(cells)


def white_noise(ctx, inputs, params):
    w, h = ctx.size
    c = int(params["cells"])
    s = rng.hash_seed(ctx.seed, params["seed"])
    X, Y = np.meshgrid(_cell(w, c), _cell(h, c), indexing="xy")
    return {"out": rng.u01(rng.hash2(s, X, Y)).astype(F32)}
