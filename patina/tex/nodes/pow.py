"""pow: Raises each channel to a fixed exponent; values at or below 0 give 0."""

from patina.core.registry import Float, GrayOrColor, Like, node


@node(
    "pow", category="math", version=1,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "exponent": Float(0.0, 8.0, default=2.0, doc="the power; 2 squares, 0.5 is the square root"),
    },
    tileable=True, res_stable=True,
    wgsl="math/pow.wgsl", entry="main",
    reference="patina.tex.reference.arith:pow",
    ranges={"out": (0.0, 1.0)},
    doc="Raises each channel to a fixed exponent; values at or below 0 give 0. The output has the type of x.",
)
def pow(ctx, x, exponent): ...
