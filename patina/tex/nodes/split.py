"""split: the r, g, b channels of a colour field as three gray fields."""

from patina.core.registry import Color, Gray, node


@node(
    "split", category="colour", version=1,
    inputs={"x": Color},
    outputs={"r": Gray, "g": Gray, "b": Gray}, default_output="r",
    params={},
    tileable=True, res_stable=True,
    wgsl="colour/split.wgsl", entry="main",
    reference="patina.tex.reference.colour:split",
    ranges={"r": (0.0, 1.0), "g": (0.0, 1.0), "b": (0.0, 1.0)},
    doc="Splits a colour into its red, green and blue channels (x.r, x.g, x.b), each a Gray field.",
)
def split(ctx, x): ...
