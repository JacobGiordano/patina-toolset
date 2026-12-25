"""sin: sine per channel (radians)."""

from patina.core.registry import Like, Numeric, node


@node(
    "sin", category="math", version=1,
    inputs={"x": Numeric},
    outputs={"out": Like("x")}, default_output="out",
    params={},
    tileable=True, res_stable=True,
    wgsl="math/sin.wgsl", entry="main",
    reference="patina.tex.reference.arith:sin",
    ranges={"out": (-1.0, 1.0)},
    doc="Sine per channel, x in radians (-1..1). n waves across a 0..1 ramp: 0.5 + 0.5 * sin(r * 6.2832 * n) "
        "(a whole n keeps it tiling); ripples around a centre: sin(distance * 6.2832 * n). For plain "
        "stripes waves(...) is simpler. The output has the type of x.",
)
def sin(ctx, x): ...
