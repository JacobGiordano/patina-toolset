"""slope_blur: blur along the slope of a second field."""

from patina.core.registry import Enum, Gray, GrayOrColor, Int, Length, Like, TestSpec, Vec2, kernel, node

SLOPE_GRAD = kernel("slope_grad", "filter/slope_grad.wgsl",
                    inputs={"src": Gray}, outputs={"dst": Vec2}, neighbourhood=True)
SLOPE_MARCH = kernel("slope_march", "filter/slope_march.wgsl",
                     params=[("step", "f32"), ("samples", "i32"), ("mode", "u32")],
                     inputs={"x": GrayOrColor, "grad": Vec2}, outputs={"out": Like("x")}, neighbourhood=True)
MODES = ("average", "min", "max")


def _passes(plan):
    g = plan.temp(Vec2)
    plan.dispatch(SLOPE_GRAD, inputs={"src": plan.input("slope")}, outputs={"dst": g},
                  label="slope_grad")
    samples = int(plan.params["samples"])
    plan.dispatch(SLOPE_MARCH,
                  params={"step": plan.params["intensity"] / samples, "samples": samples,
                          "mode": MODES.index(plan.params["mode"])},
                  inputs={"x": plan.input("x"), "grad": g}, outputs={"out": plan.output("out")},
                  label="slope_march")


@node(
    "slope_blur", category="filter", version=1,
    inputs={"x": GrayOrColor, "slope": Gray},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "intensity": Length(-0.1, 0.1, default=0.02,
                            doc="how far to smear, as a fraction of the tile width; positive "
                                "follows the slope uphill, negative downhill"),
        "samples": Int(1, 32, default=8, doc="steps along the path; more = smoother, slower"),
        "mode": Enum(*MODES, default="average",
                     doc="average blurs; min / max smear dark / bright values along the slope "
                         "(eroded or melted looks)"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    passes=_passes, kernels=(SLOPE_GRAD, SLOPE_MARCH),
    reference="patina.tex.reference.slope_blur:slope_blur",
    ranges={"out": (0.0, 1.0)},
    # The resolution check's slope has 16-32 cycles per tile: its uphill direction turns within
    # one 512 texel, so a smear longer than ~0.02 tile ends in different places at 512 and 2048.
    # Real slope fields are stable at full intensity (perlin freq 4/8/16 as slope, intensity 0.1:
    # mean difference 0.0003/0.0011/0.0035, checked 2026-12-20).
    tests=TestSpec(res_limits={"intensity": 0.02}),
    doc="Smears x along the slope of a second field (slope, e.g. a noise): each texel looks "
        "along the uphill direction of slope at that texel, for intensity (fraction of the tile "
        "width), and combines the values it passes. Flat parts of slope do not move.",
)
def slope_blur(ctx, x, slope, intensity, samples, mode): ...
