"""tile_random: a random value and colour per id."""

from patina.core.registry import Color, Gray, GrayOrId, Seed, TestSpec, node


@node(
    "tile_random", category="id", version=2,
    inputs={"id": GrayOrId},
    outputs={"value": Gray, "color": Color}, default_output="value",
    params={"seed": Seed()},
    tileable=True, res_stable=True, neighbourhood=False,
    wgsl="id/tile_random.wgsl", entry="main",
    reference="patina.tex.reference.tile_random:tile_random",
    ranges={"value": (0.0, 1.0), "color": (0.0, 1.0)},
    # The generic resolution check feeds a smooth gradient as the id, so every texel is its
    # own id and the output is white noise at both sizes. With a real id field (cells that
    # are constant over many texels) the node is resolution-stable; tests/test_spatial_nodes.py
    # checks that with a cell-constant id.
    tests=TestSpec(skip=("resolution",),
                   skip_reason="needs a cell-constant id input; tests/test_spatial_nodes.py "
                               "checks resolution stability with one"),
    doc="Gives every id its own random value in [0, 1) (value) and random linear colour "
        "(color). Takes the Id output of tiles, masonry, planks, hex and scatter, or the Gray id "
        "of worley (in [0, 1)). Id 0 (scatter's 'no stamp') gets a value like any other id. Ids "
        "are read per texel, never interpolated, so feed the id output directly.",
)
def tile_random(ctx, id, seed): ...
