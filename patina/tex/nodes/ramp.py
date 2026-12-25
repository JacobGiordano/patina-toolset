"""ramp: gray to colour through gradient stops (a gradient map)."""

from patina.core.registry import Color, ColorStops, Enum, Gray, node
from patina.tex.reference.colour import ramp_range, ramp_table


@node(
    "ramp", category="colour", version=1,
    inputs={"x": Gray},
    outputs={"out": Color}, default_output="out",
    params={
        "stops": ColorStops(("#000000", "#ffffff"),
                            doc="colours from x = 0 to x = 1: [\"#hex\", ...] evenly spaced, or "
                                "[(position, \"#hex\"), ...]; 1 to 16 stops"),
        "interpolation": Enum("linear", "smooth", "constant", default="linear",
                              doc="linear blend, smooth (eased) blend, or constant: each stop's "
                                  "colour, unblended, from its position up to the next stop (a "
                                  "discrete pick: give (position, colour) pairs, so the shares "
                                  "are the gaps; evenly spread hex colours give the last one "
                                  "only at x = 1)"),
    },
    tileable=True, res_stable=True,
    wgsl="colour/ramp.wgsl", entry="main",
    table=lambda ctx, params: ramp_table(params["stops"]), table_type="vec4<f32>",
    reference="patina.tex.reference.colour:ramp",
    ranges=ramp_range,
    doc="Colours a gray field: each value picks a colour along the stops (blended in linear RGB). "
        "Values below the first stop or above the last take that stop's colour. A colour per "
        "tile, stone or chip from a fixed palette, with weights: ramp(tile_random(t.id).value, "
        "[(0, \"#e8e4dc\"), (0.5, \"#2b2b2b\"), (0.85, \"#9c3b2a\")], interpolation=\"constant\") "
        "gives 50 % the first, 35 % the second, 15 % the third.",
)
def ramp(ctx, x, stops, interpolation): ...
