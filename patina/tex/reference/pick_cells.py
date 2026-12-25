"""numpy reference for pick_cells: a mask of chosen cells of a tiles/planks/hex grid.

The host builds a table with one entry per id (index 0 = no cell, then 1 + row x columns + column):
1.0 for a picked cell, 0.0 otherwise. Listed cells are picked first; then ``count`` more are drawn from
the rest, the ones with the smallest hash u01(hash2(s, id, 0x51C)) (s = the node's stream), so the
choice depends only on the seeds and the grid size. The shader reads table[id] (0 for ids past it).
"""

from __future__ import annotations

import numpy as np

from patina.core.registry import RegistryError
from patina.tex.reference import rng

F32 = np.float32


def pick_table(ctx, p) -> np.ndarray:
    cols, rows = int(p["columns"]), int(p["rows"])
    n = cols * rows
    t = np.zeros(n + 1, dtype=F32)
    for c, r in p["cells"]:
        if not (0 <= c < cols and 0 <= r < rows):
            raise RegistryError(f"pick_cells: cell ({c}, {r}) is outside the grid of {cols} columns x {rows} rows "
                                f"(columns 0 to {cols - 1}, rows 0 to {rows - 1})")
        t[1 + r * cols + c] = 1.0
    k = int(p["count"])
    if k > 0:
        free = np.flatnonzero(t[1:] == 0) + 1
        s = rng.hash_seed(ctx.seed, p["seed"])
        h = rng.u01(rng.hash2(s, free.astype(np.uint32), np.uint32(0x51C)))
        order = np.argsort(h, kind="stable")
        t[free[order[:k]]] = 1.0          # a count past the free cells picks all of them
    return t


def pick_cells(ctx, inputs, p):
    t = pick_table(ctx, p)
    ids = inputs["id"].astype(np.int64)
    out = np.where(ids < len(t), t[np.minimum(ids, len(t) - 1)], F32(0.0)).astype(F32)
    return {"mask": out}
