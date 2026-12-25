"""numpy mirror of the generated fetch_<input>() / store_<output>() helpers (internals 2.5).

References of polymorphic nodes compute in four channels, as the WGSL does:
``fetch`` widens any field to (h, w, 4) (Gray -> (v, v, v, 1), Vec2 -> (x, y, 0, 0));
``store`` turns a (h, w, 4) result back into the array of the output type
(Gray -> channel 0, Color -> A = 1, Vec2 -> two channels, Vec3 -> W = 0).
The types come from ``ctx.type_of(name)`` (the harness fills ``ctx.types``); without
them they are guessed from the array shape (4 channels -> Color).
"""

from __future__ import annotations

import numpy as np

F32 = np.float32
CHANNELS = {"Gray": 1, "Color": 3, "Vec2": 2, "Vec3": 3}


def guess_type(a: np.ndarray) -> str:
    if a.ndim == 2:
        return "Gray"
    return {2: "Vec2", 4: "Color"}[a.shape[-1]]


def type_of(ctx, name: str, a: np.ndarray | None = None) -> str:
    t = ctx.type_of(name) if hasattr(ctx, "type_of") else None
    return t or guess_type(a)


def widest(types) -> str:
    other = {t for t in types if t != "Gray"}
    return other.pop() if other else "Gray"


def fetch(a: np.ndarray, t: str) -> np.ndarray:
    a = np.asarray(a, dtype=F32)
    h, w = a.shape[:2]
    out = np.zeros((h, w, 4), dtype=F32)
    if t == "Gray":
        v = a if a.ndim == 2 else a[..., 0]
        out[..., 0] = out[..., 1] = out[..., 2] = v
        out[..., 3] = 1.0
    elif t == "Vec2":
        out[..., :2] = a[..., :2]
    else:
        out[..., :3] = a[..., :3]
        out[..., 3] = 1.0 if t == "Color" else 0.0
    return out


def store(v: np.ndarray, t: str) -> np.ndarray:
    v = np.asarray(v, dtype=F32)
    if t == "Gray":
        return v[..., 0].copy()
    if t == "Vec2":
        return v[..., :2].copy()
    out = v.copy()
    out[..., 3] = 1.0 if t == "Color" else 0.0
    return out
