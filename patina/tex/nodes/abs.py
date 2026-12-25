"""abs: Absolute value per channel."""

from patina.core.registry import Like, Numeric, node


@node(
    "abs", category="math", version=1,
    inputs={"x": Numeric},
    outputs={"out": Like("x")}, default_output="out",
    params={},
    tileable=True, res_stable=True,
    wgsl="math/abs.wgsl", entry="main",
    reference="patina.tex.reference.arith:abs",
    ranges={"out": (0.0, 1.0)},
    doc="Absolute value per channel. The output has the type of x.",
)
def abs(ctx, x): ...
