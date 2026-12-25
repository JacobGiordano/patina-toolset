"""fract: the part after the decimal point (x - floor(x)), per channel."""

from patina.core.registry import Like, Numeric, node


@node(
    "fract", category="math", version=1,
    inputs={"x": Numeric},
    outputs={"out": Like("x")}, default_output="out",
    params={},
    tileable=True, res_stable=True,
    wgsl="math/fract.wgsl", entry="main",
    reference="patina.tex.reference.arith:fract",
    ranges={"out": (0.0, 1.0)},
    doc="The part after the decimal point, x - floor(x), per channel (0 to just under 1): repeats a ramp. "
        "fract(t.uv.y * 4) gives four bands inside every tile; fract(4 * x) of a 0..1 field folds it into "
        "four sawtooth steps. Tiles when x tiles (on a ramp such as uv.y, a whole-number factor keeps "
        "the bands whole). The output has the type of x.",
)
def fract(ctx, x): ...
