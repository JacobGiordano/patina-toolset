"""curve: Tone curve per channel: a smooth curve through the control points that never overshoots them (monotone cubic); flat beyond the first and last point."""

from patina.core.registry import GrayOrColor, Like, Points, node
from patina.tex.reference.tone import curve_range, curve_table


@node(
    "curve", category="tone", version=1,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "points": Points(((0.0, 0.0), (0.25, 0.18), (0.75, 0.82), (1.0, 1.0)), doc="control points (x, y) in 0..1, x increasing; 2 to 16 points"),
    },
    tileable=True, res_stable=True,
    wgsl="tone/curve.wgsl", entry="main",
    table=lambda ctx, params: curve_table(params["points"]), table_type="vec4<f32>",
    reference="patina.tex.reference.tone:curve",
    ranges=curve_range,
    doc="Tone curve per channel: a smooth curve through the control points that never overshoots them (monotone cubic); flat beyond the first and last point. Gray or Color; the output has the type of x.",
)
def curve(ctx, x, points): ...
