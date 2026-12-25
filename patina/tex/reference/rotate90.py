"""numpy reference for rotate90: quarter turns clockwise on screen (square tiles)."""

from __future__ import annotations

import numpy as np

from patina.tex.reference.spatial import F32


def rotate_index(n: int, turns: int):
    """(src_y, src_x) index arrays for out[y, x]; the shader uses the same table."""
    Y, X = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    m = n - 1
    t = int(turns) % 4
    if t == 0:
        return Y, X
    if t == 1:      # clockwise: out(x, y) = in(y, m - x)
        return m - X, Y
    if t == 2:
        return m - Y, m - X
    return X, m - Y  # counter-clockwise: out(x, y) = in(m - y, x)


def rotate90(ctx, inputs, params):
    x = np.asarray(inputs["x"], dtype=F32)
    sy, sx = rotate_index(x.shape[0], params["turns"])
    return {"out": np.ascontiguousarray(x[sy, sx])}
