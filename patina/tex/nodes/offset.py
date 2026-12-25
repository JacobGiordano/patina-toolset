"""offset: wrapped shift of the tile by a fraction of its size."""

from patina.core.registry import GrayOrColor, Like, Vec2Param, node


@node(
    "offset", category="filter", version=1,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "shift": Vec2Param(-1.0, 1.0, default=(0.5, 0.5),
                           doc="(x, y) shift as fractions of the tile; content moves right and down "
                               "for positive values and wraps around; (0.5, 0.5) brings the corners "
                               "to the centre, useful to check for seams"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    wgsl="filter/offset.wgsl", entry="main",
    reference="patina.tex.reference.offset:offset",
    ranges={"out": (0.0, 1.0)},
    doc="Shifts the tile by shift (fractions of the tile width and height) with wrap-around; "
        "shifts that are not whole texels are read bilinearly.",
)
def offset(ctx, x, shift): ...
