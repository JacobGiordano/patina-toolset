"""hex: hexagonal tiles (pointy top, offset rows) that wrap with an even row count."""

from patina.core.registry import IntVec2Param, Seed, node
from patina.tex.nodes.tiles import (TILE_OUTPUTS, TILE_TESTS, TILES_K, bevel_param,
                                    dispatch_tiles, gap_param, height_var_param, wear_param)
from patina.tex.reference.tiles import tiles_ranges


def hex_passes(plan):
    dispatch_tiles(plan, "hex")


@node(
    "hex", category="pattern", version=4,
    outputs=TILE_OUTPUTS, default_output="height",
    params={
        "count": IntVec2Param(1, 64, default=(7, 8),
                              doc="hexagons per row and rows per tile; an odd row count is "
                                  "rounded up to even so the offset rows wrap; rows close to "
                                  "1.15 x count[0] keep the hexagons regular, e.g. (7, 8)"),
        "gap": gap_param(0.004),
        "bevel": bevel_param(0.008),
        "height_var": height_var_param(0.0),
        "wear": wear_param(0.0, "0.2 = old floor tiles, 0.5 = worn pavers, 1 = crumbling"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    passes=hex_passes, kernels=(TILES_K,),
    reference="patina.tex.reference.tiles:hex",
    ranges=tiles_ranges,
    tests=TILE_TESTS,
    doc="Hexagonal tiles, pointy top, every other row shifted half a hexagon, stretched to fill "
        "the tile. Same outputs as tiles (height, id, edge, uv in the hexagon's bounding box). "
        "Use for hex floor tiles, honeycomb, scales.",
)
def hex(ctx, count, gap, bevel, height_var, wear, seed): ...  # noqa: A001
