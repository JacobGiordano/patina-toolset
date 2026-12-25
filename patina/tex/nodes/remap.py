"""remap: Straight-line map of each channel from from_lo..from_hi to to_lo..to_hi; not clamped unless clamp=True (heights and other unbounded values)."""

from patina.core.registry import FP32_EPS, Bool, Float, GrayOrColor, Like, TestSpec, node
from patina.tex.reference.tone import remap_range


@node(
    "remap", category="tone", version=1,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "from_lo": Float(-10.0, 10.0, default=0.0, doc="input value that maps to to_lo"),
        "from_hi": Float(-10.0, 10.0, default=1.0, doc="input value that maps to to_hi"),
        "to_lo": Float(-10.0, 10.0, default=0.0, doc="output at from_lo"),
        "to_hi": Float(-10.0, 10.0, default=1.0, doc="output at from_hi"),
        "clamp": Bool(False, doc="keep the result between to_lo and to_hi"),
    },
    tileable=True, res_stable=True,
    wgsl="tone/remap.wgsl", entry="main",
    reference="patina.tex.reference.tone:remap",
    ranges=remap_range,
    # A linear map with gain up to 20 (to_lo/to_hi in -10..10) multiplies the input's own
    # point-sample vs box-average difference; the relative bound (0.1 x |f(x) - x|) still applies.
    # reference_rtol: (v - from_lo) / (from_hi - from_lo) is a division (2.5 ulp allowed in WGSL); a
    # narrow input range (|from_hi - from_lo| down to the 1e-6 guard) gives outputs in the
    # thousands, where 1 ulp is far above the absolute 1e-5. The error stays a few ulp of the output:
    # from_hi - from_lo is exact for f32 inputs within 2x of each other (Sterbenz), so there is no
    # cancellation to guard against beyond the existing 1e-6 floor.
    tests=TestSpec(res_tol=0.1, reference_rtol=4 * FP32_EPS),
    doc="Straight-line map of each channel from from_lo..from_hi to to_lo..to_hi; not clamped unless clamp=True (heights and other unbounded values). An input range narrower than 1e-6 counts as 1e-6. Gray or Color; the output has the type of x.",
)
def remap(ctx, x, from_lo, from_hi, to_lo, to_hi, clamp): ...
