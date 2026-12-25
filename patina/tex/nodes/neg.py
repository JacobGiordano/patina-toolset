"""neg: Negation -v (the recipe's unary minus)."""

from patina.core.registry import Like, Numeric, node


@node(
    "neg", category="math", version=1,
    inputs={"a": Numeric},
    outputs={"out": Like("a")}, default_output="out",
    params={},
    tileable=True, res_stable=True,
    wgsl="math/neg.wgsl", entry="main",
    reference="patina.tex.reference.arith:neg",
    ranges={"out": (-1.0, 0.0)},
    doc="Negation -v (the recipe's unary minus). The output has the type of a.",
)
def neg(ctx, a): ...
