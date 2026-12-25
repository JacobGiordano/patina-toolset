"""repeat: the input tiled count x count times inside the tile."""

from patina.core.registry import GrayOrColor, Int, Like, TestSpec, node


@node(
    "repeat", category="filter", version=1,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "count": Int(1, 16, default=2,
                     doc="copies per side: the input is shrunk to 1/count of the tile and "
                         "repeated count x count times"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    wgsl="filter/repeat.wgsl", entry="main",
    reference="patina.tex.reference.repeat:repeat",
    ranges={"out": (0.0, 1.0)},
    # repeat scales the image: shifting the input by k shifts the output by k / count,
    # so f(roll(x, k)) == roll(f(x), k) does not hold by design. tests/test_spatial_nodes.py
    # checks the property that does hold (a shift by count * k moves the output by k).
    tests=TestSpec(skip=("roll",), skip_reason="scales the image, so it is not shift-invariant; "
                                               "tests/test_spatial_nodes.py checks its own shift rule"),
    doc="Shrinks the input to 1/count of the tile and repeats it count x count times "
        "(each output texel averages the count x count input texels it covers).",
)
def repeat(ctx, x, count): ...
