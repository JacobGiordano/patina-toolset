"""split_vec2: the x and y components of a Vec2 field as two gray fields (recipe: v.x, v.y)."""

from patina.core.registry import Gray, Vec2, node


@node(
    "split_vec2", category="math", version=1,
    inputs={"v": Vec2},
    outputs={"x": Gray, "y": Gray}, default_output="x",
    params={},
    tileable=True, res_stable=True,
    wgsl="math/split_vec2.wgsl", entry="main",
    reference="patina.tex.reference.vec2:split_vec2",
    ranges=None,
    doc="Splits a Vec2 field into its x and y components, each a Gray field. A recipe usually writes "
        "v.x and v.y instead (tiles(...).uv.x is the position along each tile, 0 at its left end, 1 at "
        "its right). Values are passed through unchanged (not clamped).",
)
def split_vec2(ctx, v): ...
