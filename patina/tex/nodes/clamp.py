"""clamp: Clamps each channel to lo..hi (hi wins when lo > hi)."""

from patina.core.registry import Float, Like, Numeric, node
from patina.tex.reference.arith import clamp_range


@node(
    "clamp", category="math", version=1,
    inputs={"x": Numeric},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "lo": Float(-10.0, 10.0, default=0.0, doc="lowest value kept"),
        "hi": Float(-10.0, 10.0, default=1.0, doc="highest value kept"),
    },
    tileable=True, res_stable=True,
    wgsl="math/clamp.wgsl", entry="main",
    reference="patina.tex.reference.arith:clamp",
    ranges=clamp_range,
    doc="Clamps each channel to lo..hi (hi wins when lo > hi). The output has the type of x.",
)
def clamp(ctx, x, lo, hi): ...
