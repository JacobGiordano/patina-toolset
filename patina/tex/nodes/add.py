"""add: arithmetic node behind the recipe operators (internals 1.2); Numeric -> Like(a, b)."""

from patina.core.registry import Like, Numeric, node


@node(
    "add", category="math", version=1,
    inputs={"a": Numeric, "b": Numeric},
    outputs={"out": Like("a", "b")}, default_output="out",
    params={},
    tileable=True, res_stable=True,
    wgsl="math/add.wgsl", entry="main",
    reference="patina.tex.reference.arith:add",
    ranges={"out": (0.0, 2.0)},
    doc="Sum a + b (the recipe's +). Gray broadcasts to the other input's type.",
)
def add(ctx, a, b): ...
