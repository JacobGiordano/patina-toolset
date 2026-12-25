"""numpy reference for tile_random: one random value and colour per id."""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.spatial import F32


def id_key(idf: np.ndarray) -> np.ndarray:
    """Gray id in [0, 1) -> u32 key: u32(id * 2^24), the inverse of u01()."""
    v = np.clip(np.asarray(idf, dtype=F32), F32(0.0), F32(1.0)) * F32(16777216.0)
    return v.astype(np.uint32)


def tile_random(ctx, inputs, params):
    idv = np.asarray(inputs["id"])
    # Id fields (uint32) are their own key; Gray ids go back to the integer they came from
    k = idv.astype(np.uint32) if idv.dtype.kind in "ui" else id_key(idv)
    s = rng.hash_seed(ctx.seed, params["seed"])
    value = rng.u01(rng.hash3(s, k, 0, 0))
    r = rng.u01(rng.hash3(s, k, 1, 0))
    g = rng.u01(rng.hash3(s, k, 2, 0))
    b = rng.u01(rng.hash3(s, k, 3, 0))
    color = np.stack([r, g, b, np.ones_like(r)], axis=-1).astype(F32)
    return {"value": value.astype(F32), "color": color}
