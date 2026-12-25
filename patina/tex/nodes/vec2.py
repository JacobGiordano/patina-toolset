"""vec2: two gray fields as the components of a Vec2 field (for warp(by=...))."""

from patina.core.registry import Gray, Vec2, node


@node(
    "vec2", category="math", version=1,
    inputs={"x": Gray, "y": Gray},
    outputs={"out": Vec2}, default_output="out",
    params={},
    tileable=True, res_stable=True,
    wgsl="math/vec2.wgsl", entry="main",
    reference="patina.tex.reference.vec2:vec2",
    ranges=None,
    doc="Builds a Vec2 field from two Gray fields (x and y components, not clamped). Use it to move "
        "pixels with warp(x, by=vec2(dx, dy), amount=a): each texel moves by (dx, dy) x a tile widths "
        "(+x right, +y down). With per-tile values, e.g. dx = tile_random(planks(...).id).value - 0.5, "
        "every board shows its own part of a grain field.",
)
def vec2(ctx, x, y): ...
