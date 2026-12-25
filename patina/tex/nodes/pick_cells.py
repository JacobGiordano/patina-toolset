"""pick_cells: a mask of chosen cells of a grid (one missing brick, three cracked tiles)."""

from patina.core.registry import Cells, Gray, Id, Int, Seed, TestSpec, node
from patina.tex.reference.pick_cells import pick_table


def _cells(rng_):
    n = int(rng_.integers(0, 6))
    return tuple((int(c), int(r)) for c, r in rng_.integers(0, 4, (n, 2)))


@node(
    "pick_cells", category="id", version=1,
    inputs={"id": Id},
    outputs={"mask": Gray}, default_output="mask",
    params={
        "columns": Int(1, 128, default=4,
                       doc="columns of the grid the id comes from (its count[0])"),
        "rows": Int(1, 128, default=4,
                    doc="rows of the grid (its count[1]; hex: count[1] rounded up to even)"),
        "cells": Cells((), hi=127, min_len=0, max_len=256,
                       doc="cells to pick, as (column, row) counted from 0 (id 1 + row x columns + "
                           "column): row 0 is the top row (with the default align it straddles the top "
                           "edge), column 0 the first from the left (with the default align it starts "
                           "half a cell in); e.g. [(4, 9), (0, 2)]"),
        "count": Int(0, 4096, default=0,
                     doc="this many more cells, chosen at random from the rest (0 = only the listed ones; more than there are = all)"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True, neighbourhood=False,
    wgsl="id/pick_cells.wgsl", entry="main",
    table=lambda ctx, params: pick_table(ctx, params), table_type="f32",
    reference="patina.tex.reference.pick_cells:pick_cells",
    ranges={"mask": (0.0, 1.0)},
    # cells and count must fit the grid; the fuzz keeps them inside the default 4 x 4 grid (the
    # harness's id inputs are 1..16) and draws at least one random cell, so a seed change shows
    tests=TestSpec(fuzz_overrides={"columns": lambda rng: 4, "rows": lambda rng: 4, "cells": _cells,
                                   "count": lambda rng: int(rng.integers(1, 5))}),
    doc="1 on chosen cells of a tiles, planks or hex grid, 0 elsewhere (gap texels count with "
        "their cell): one missing brick, three cracked tiles, a parking bay. Easiest through the grid "
        "itself: wall.pick(cells=[(4, 9)]), wall.pick(count=3, seed=2), wall.cell(4, 9) (columns and "
        "rows are filled in). Cells are (column, row) from 0 at the top-left; id = 1 + row x columns + "
        "column. With row_offset, even rows (0, 2, ...) shift by -row_offset/2 and odd rows by "
        "+row_offset/2. Multiply by (1 - grid.edge) for the face only.",
)
def pick_cells(ctx, id, columns, rows, cells, count, seed): ...
