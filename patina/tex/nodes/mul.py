"""mul: arithmetic node behind the recipe operators (internals 1.2); Numeric -> Like(a, b)."""

from patina.core.registry import Like, Numeric, node


@node(
    "mul", category="math", version=1,
    inputs={"a": Numeric, "b": Numeric},
    outputs={"out": Like("a", "b")}, default_output="out",
    params={},
    tileable=True, res_stable=True,
    wgsl="math/mul.wgsl", entry="main",
    reference="patina.tex.reference.arith:mul",
    ranges={"out": (0.0, 1.0)},
    doc="Product a * b (the recipe's *). Gray broadcasts to the other input's type.",
)
def mul(ctx, a, b): ...
