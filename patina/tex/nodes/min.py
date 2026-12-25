"""min: arithmetic node behind the recipe operators (internals 1.2); Numeric -> Like(a, b)."""

from patina.core.registry import Like, Numeric, node


@node(
    "min", category="math", version=1,
    inputs={"a": Numeric, "b": Numeric},
    outputs={"out": Like("a", "b")}, default_output="out",
    params={},
    tileable=True, res_stable=True,
    wgsl="math/min.wgsl", entry="main",
    reference="patina.tex.reference.arith:min",
    ranges={"out": (0.0, 1.0)},
    doc="Per-channel minimum of a and b (min(a, b) in a recipe).",
)
def min(ctx, a, b): ...
