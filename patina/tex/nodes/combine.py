"""combine: three gray fields as the channels of a colour field."""

from patina.core.registry import Color, Gray, node


@node(
    "combine", category="colour", version=1,
    inputs={"r": Gray, "g": Gray, "b": Gray},
    outputs={"out": Color}, default_output="out",
    params={},
    tileable=True, res_stable=True,
    wgsl="colour/combine.wgsl", entry="main",
    reference="patina.tex.reference.colour:combine",
    ranges={"out": (0.0, 1.0)},
    doc="Builds a colour from three Gray fields used as its red, green and blue channels (linear).",
)
def combine(ctx, r, g, b): ...
