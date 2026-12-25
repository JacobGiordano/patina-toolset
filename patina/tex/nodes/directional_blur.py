"""directional_blur: blur along one direction (motion-blur streaks)."""

from patina.core.registry import Float, GrayOrColor, Length, Like, node
from patina.tex.reference.directional_blur import dblur_table


def _table(ctx, params):
    return dblur_table(params["angle"], params["length"])


@node(
    "directional_blur", category="filter", version=1,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "angle": Float(0.0, 180.0, default=0.0,
                       doc="direction of the streaks in degrees: 0 = horizontal, 90 = vertical, "
                           "counter-clockwise on screen"),
        "length": Length(0.0, 0.25, default=0.02,
                         doc="total streak length as a fraction of the tile width (centred on "
                             "each texel)"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    wgsl="filter/directional_blur.wgsl", entry="main",
    table=_table, table_type="vec4<f32>",
    reference="patina.tex.reference.directional_blur:directional_blur",
    ranges={"out": (0.0, 1.0)},
    doc="Averages along a straight line through each texel (streaks, brushed metal, rain "
        "smears); angle in degrees, length as a fraction of the tile width, wrapped.",
)
def directional_blur(ctx, x, angle, length): ...
