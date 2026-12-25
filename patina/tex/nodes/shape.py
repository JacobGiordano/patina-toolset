"""shape: one centred, wrapped signed-distance shape with a mask and its distance field."""

from patina.core.registry import Enum, Float, Gray, Int, Length, TestSpec, Vec2Param, node
from patina.tex.reference.shape import SHAPES


@node(
    "shape", category="shape", version=1,
    outputs={"mask": Gray, "sdf": Gray}, default_output="mask",
    params={
        "shape": Enum(*SHAPES, default="disc",
                      doc="disc, rectangle, rounded_rect, polygon (regular, sides; odd counts have a "
                          "corner pointing up), star (sides points), ellipse (size = full "
                          "length and width), lozenge (a rhombus: size = its two diagonals, "
                          "corners rounded by roundness; tread-plate bars, diamonds)"),
        "size": Vec2Param(0.0, 1.0, default=(0.5, 0.5),
                          doc="full width and height as fractions of the tile; disc, polygon and "
                              "star use size[0] as the diameter of their outer circle; ellipse and lozenge use both"),
        "sides": Int(3, 12, default=6, doc="polygon sides or star points"),
        "star_depth": Float(0.0, 1.0, default=0.5,
                            doc="star only: 0 = plain polygon, 0.5 = classic star, 1 = thin spikes"),
        "roundness": Float(0.0, 1.0, default=0.25,
                           doc="rounded_rect: corner radius as a fraction of the half of the "
                               "shorter side (1 = stadium/disc ends); lozenge: how round its "
                               "corners are (0 = sharp, 1 = round tips)"),
        "rotation": Float(-180.0, 180.0, default=0.0, doc="rotation in degrees, clockwise"),
        "center": Vec2Param(0.0, 1.0, default=(0.5, 0.5),
                            doc="centre in tile fractions, (0, 0) = top-left corner"),
        "softness": Length(0.0, 0.1, default=0.0,
                           doc="width of the mask's edge ramp, fraction of the tile width (0 = "
                               "one texel, anti-aliased)"),
    },
    tileable=True, res_stable=True,
    wgsl="shape/shape.wgsl", entry="main",
    reference="patina.tex.reference.shape:shape",
    ranges={"mask": (0.0, 1.0), "sdf": (-0.5, 0.75)},
    tests=TestSpec(
        reference_tol=1e-4,  # atan2/cos/sin of f32 texel offsets, a few ulp per device
        skip=("seam",),
        skip_reason=(
            "the sdf of one shape on a torus has a true crease on the line opposite the "
            "centre (distances to the shape and to its wrapped copy meet there), which for "
            "a centred shape is the tile border; the seam check reads that crease as a seam. "
            "tests/test_patterns.py proves the wrap exactly (half-tile centre shift == roll) "
            "and runs the seam check on the mask")),
    doc="One signed-distance shape, wrapped across the tile border. mask: 1 inside, 0 outside, "
        "anti-aliased edge (softness widens it). sdf: signed distance to the outline in tile "
        "fractions, negative inside (ellipse: approximate, exact on its axes). Use for stamps, "
        "decals, bevel profiles (shape.sdf). A motif in every cell of a grid: draw it once and "
        "shrink it with repeat(count=n); centre (0, 0) puts it on the cell corners (a second "
        "lozenge turned 90 degrees there gives diamond tread plate).",
)
def shape(ctx, shape, size, sides, star_depth, roundness, rotation, center, softness): ...
