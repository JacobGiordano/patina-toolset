"""hsv: hue, saturation and value adjustment of a colour field."""

from patina.core.registry import Color, Float, TestSpec, node
from patina.tex.reference.colour import hsv_range


@node(
    "hsv", category="colour", version=1,
    inputs={"x": Color},
    outputs={"out": Color}, default_output="out",
    params={
        "hue": Float(-0.5, 0.5, default=0.0, doc="hue shift in turns (0.5 = opposite colour)"),
        "saturation": Float(0.0, 4.0, default=1.0, doc="saturation multiplier; 0 is gray, capped at full"),
        "value": Float(0.0, 4.0, default=1.0, doc="brightness multiplier"),
    },
    tileable=True, res_stable=True,
    wgsl="colour/hsv.wgsl", entry="main",
    reference="patina.tex.reference.colour:hsv",
    ranges=hsv_range,
    # reference: two pow() per channel (sRGB out and back) differ from numpy by a few ulp each.
    # resolution: value up to 4 is a gain of up to ~28 in linear light, which multiplies the input's
    # own point-sample vs box-average difference; the relative bound still applies.
    tests=TestSpec(reference_tol=1e-4, res_tol=0.05),
    doc="Shifts hue and scales saturation and brightness, the way an image editor does (works on the "
        "sRGB-encoded colour, so steps look even).",
)
def hsv(ctx, x, hue, saturation, value): ...
