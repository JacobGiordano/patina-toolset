"""grayscale: luminance of a colour field."""

from patina.core.registry import Color, Gray, node


@node(
    "grayscale", category="colour", version=1,
    inputs={"x": Color},
    outputs={"out": Gray}, default_output="out",
    params={},
    tileable=True, res_stable=True,
    wgsl="colour/grayscale.wgsl", entry="main",
    reference="patina.tex.reference.colour:grayscale",
    ranges={"out": (0.0, 1.0)},
    doc="Brightness of a colour as a Gray field (Rec. 709 luminance of the linear colour).",
)
def grayscale(ctx, x): ...
