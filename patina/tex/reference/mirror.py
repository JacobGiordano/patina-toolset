"""numpy reference for mirror."""

from __future__ import annotations

import numpy as np

from patina.tex.reference.spatial import F32


def mirror_index(n: int, mode: str, other: bool) -> np.ndarray:
    i = np.arange(n)
    if mode == "flip":
        return n - 1 - i
    if other:
        return np.where(i >= n // 2, i, n - 1 - i)
    return np.where(i < n // 2, i, n - 1 - i)


def mirror(ctx, inputs, params):
    x = np.asarray(inputs["x"], dtype=F32)
    h, w = x.shape[:2]
    axis, mode, other = params["axis"], params["mode"], bool(params["other_half"])
    ix = mirror_index(w, mode, other) if axis in ("x", "both") else np.arange(w)
    iy = mirror_index(h, mode, other) if axis in ("y", "both") else np.arange(h)
    return {"out": np.ascontiguousarray(x[iy[:, None], ix[None, :]])}
