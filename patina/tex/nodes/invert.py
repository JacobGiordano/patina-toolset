"""invert: 1 - x for each channel: dark becomes light."""

from patina.core.registry import GrayOrColor, Like, node


@node(
    "invert", category="tone", version=1,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={},
    tileable=True, res_stable=True,
    wgsl="tone/invert.wgsl", entry="main",
    reference="patina.tex.reference.tone:invert",
    ranges={"out": (0.0, 1.0)},
    doc="1 - x for each channel: dark becomes light. Gray or Color; the output has the type of x.",
)
def invert(ctx, x): ...
