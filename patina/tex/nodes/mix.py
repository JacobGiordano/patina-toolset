"""mix: blend two fields with a Gray weight; colours a gray field with mix("#...", "#...", x)."""

from patina.core.registry import Gray, GrayOrColor, Like, node


@node(
    "mix", category="colour", version=1,
    inputs={"a": GrayOrColor, "b": GrayOrColor, "t": Gray},
    outputs={"out": Like("a", "b")}, default_output="out",
    params={},
    tileable=True, res_stable=True,
    wgsl="colour/mix.wgsl", entry="main",
    reference="patina.tex.reference.colour:mix",
    ranges={"out": (0.0, 1.0)},
    doc="a where t is 0, b where t is 1, a straight blend between: a * (1 - t) + b * t. a and b are "
        "Gray or Color (Gray widens to Color); mix(\"#2f5d3a\", \"#3d7048\", noise) colours a gray field.",
)
def mix(ctx, a, b, t): ...
