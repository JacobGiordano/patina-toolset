"""mod: floor modulo, x - by * floor(x / by), per channel."""

from patina.core.registry import Float, Like, Numeric, node
from patina.tex.reference.arith import mod_range


@node(
    "mod", category="math", version=1,
    inputs={"x": Numeric},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "by": Float(0.001, 100.0, default=1.0, doc="the period: the output runs 0 up to just under by"),
    },
    tileable=True, res_stable=True,
    wgsl="math/mod.wgsl", entry="main",
    reference="patina.tex.reference.arith:mod",
    ranges=mod_range,
    doc="Floor modulo per channel, x - by x floor(x / by): 0 up to just under by, also for negative x "
        "(mod(x, 0.25) repeats every quarter). The output has the type of x.",
)
def mod(ctx, x, by): ...
