"""mirror: symmetric halves or a flip, keeping the tile seamless."""

from patina.core.registry import Bool, Enum, GrayOrColor, Like, TestSpec, node


@node(
    "mirror", category="filter", version=1,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "axis": Enum("x", "y", "both", default="x",
                     doc="x mirrors left/right, y mirrors top/bottom, both does both"),
        "mode": Enum("half", "flip", default="half",
                     doc="half: one half of the tile is reflected onto the other, giving a "
                         "symmetric tile that still wraps; flip: the whole tile is flipped"),
        "other_half": Bool(default=False,
                           doc="half mode: use the right (x) / bottom (y) half as the source "
                               "instead of the left / top half"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    wgsl="filter/mirror.wgsl", entry="main",
    reference="patina.tex.reference.mirror:mirror",
    ranges={"out": (0.0, 1.0)},
    tests=TestSpec(skip=("roll",), skip_reason="a reflection reverses the shift; "
                                               "tests/test_spatial_nodes.py checks seamlessness"),
    doc="Mirrors the tile. half: reflects the left (or top) half onto the other half, so the "
        "result is symmetric and seamless; flip: flips the whole tile.",
)
def mirror(ctx, x, axis, mode, other_half): ...
