"""mix_id: one id from two patterns that lie side by side."""

from patina.core.registry import Gray, Id, node


@node(
    "mix_id", category="id", version=1,
    inputs={"a": Id, "b": Id, "t": Gray}, outputs={"id": Id}, default_output="id", params={},
    tileable=True, res_stable=True,
    wgsl="id/mix_id.wgsl", entry="main", reference="patina.tex.reference.mix_id:mix_id",
    doc="The id of a where the mask t is below 0.5, else the id of b (renumbered, so the two never share a piece). For surfaces made of "
        "several patterns, each with pieces of its own: piece = mix_id(wall.id, infill.id, window.mask), then fine_detail(id=piece), "
        "palette(id=piece), tile_random(piece) treat every piece as one. Heights and masks go through mix(a, b, t) with the same t.",
)
def mix_id(ctx, a, b, t): ...
