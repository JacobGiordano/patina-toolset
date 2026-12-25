"""cavity: how far each texel lies below its surroundings."""

from patina.core.registry import Float, Gray, Length, TestSpec, kernel, node
from patina.tex.nodes._spatial import BLUR_KERNELS, blur_shift_tol, emit_blur

CAVITY_COMBINE = kernel("cavity_combine", "height/cavity_combine.wgsl",
                        params=[("strength", "f32")],
                        inputs={"h": Gray, "b": Gray}, outputs={"dst": Gray})


def _passes(plan):
    h = plan.input("height")
    b = plan.temp(Gray)
    emit_blur(plan, h, b, plan.params["radius"], "cavity_blur")
    plan.dispatch(CAVITY_COMBINE, params={"strength": plan.params["strength"]},
                  inputs={"h": h, "b": b}, outputs={"dst": plan.output("out")}, label="cavity")


def _roll_tol(params, size, shift):
    return max(1e-4, float(params["strength"]) * blur_shift_tol(params["radius"], size, shift))


@node(
    "cavity", category="height", version=1,
    inputs={"height": Gray},
    outputs={"out": Gray}, default_output="out",
    params={
        "radius": Length(0.002, 0.1, default=0.01,
                         doc="size of the surroundings compared against, as a fraction of the "
                             "tile width (a blur sigma). Against the feature: about a quarter of a "
                             "dent's or cell's radius marks only creases and the deepest part; about "
                             "the feature's radius or more darkens whole dents and cells (discs)"),
        "strength": Float(0.0, 100.0, default=10.0,
                          doc="gain: how quickly a pit goes black (per height unit of depth)"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    passes=_passes, kernels=BLUR_KERNELS + (CAVITY_COMBINE,),
    reference="patina.tex.reference.blurred:cavity",
    ranges={"out": (0.0, 1.0)},
    # res_tol: the output is strength x (blur(h) - h), so the 512-vs-2048 sampling difference
    # of the input arrives multiplied by strength (0.0116 measured at the default 10).
    tests=TestSpec(reference_tol=1e-4, roll_tol=_roll_tol, res_tol=0.02,
                   # strength is a gain, not a length (see curvature); radius is checked at its max.
                   res_limits={"strength": 10.0}),
    doc="Cavity mask: 1 on open and raised ground, darker where the height lies below its "
        "blurred surroundings (radius, fraction of the tile width). Multiply into albedo or use "
        "as a dirt mask.",
)
def cavity(ctx, height, radius, strength): ...
