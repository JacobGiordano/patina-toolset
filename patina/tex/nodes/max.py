"""max: arithmetic node behind the recipe operators (internals 1.2); Numeric -> Like(a, b)."""

from patina.core.registry import Like, Numeric, node


@node(
    "max", category="math", version=1,
    inputs={"a": Numeric, "b": Numeric},
    outputs={"out": Like("a", "b")}, default_output="out",
    params={},
    tileable=True, res_stable=True,
    wgsl="math/max.wgsl", entry="main",
    reference="patina.tex.reference.arith:max",
    ranges={"out": (0.0, 1.0)},
    doc="Per-channel maximum of a and b (max(a, b) in a recipe).",
)
def max(ctx, a, b): ...
