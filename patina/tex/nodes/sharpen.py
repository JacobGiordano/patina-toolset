"""sharpen: unsharp mask."""

from patina.core.registry import Bool, Float, GrayOrColor, Length, Like, TestSpec, kernel, node
from patina.tex.nodes._spatial import BLUR_KERNELS, emit_blur

SHARPEN_COMBINE = kernel("sharpen_combine", "filter/sharpen_combine.wgsl",
                         params=[("amount", "f32"), ("clamp_out", "u32")],
                         inputs={"x": GrayOrColor, "b": GrayOrColor}, outputs={"dst": Like("x")})


def _passes(plan):
    x = plan.input("x")
    b = plan.temp(x.type)
    emit_blur(plan, x, b, plan.params["radius"], "sharpen_blur")
    plan.dispatch(SHARPEN_COMBINE, params={"amount": plan.params["amount"],
                                           "clamp_out": 1 if plan.params["clamp"] else 0},
                  inputs={"x": x, "b": b}, outputs={"dst": plan.output("out")}, label="sharpen")


def _ranges(p):
    if p["clamp"]:
        return {"out": (0.0, 1.0)}
    return {"out": (-float(p["amount"]), 1.0 + float(p["amount"]))}


@node(
    "sharpen", category="filter", version=1,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "amount": Float(0.0, 10.0, default=1.0, doc="strength; 0 = unchanged, 1 = doubles fine contrast"),
        "radius": Length(0.0, 0.02, default=0.002,
                         doc="size of the detail to boost (Gaussian sigma), as a fraction of the "
                             "tile width"),
        "clamp": Bool(default=True, doc="clamp the result to [0, 1]"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    passes=_passes, kernels=BLUR_KERNELS + (SHARPEN_COMBINE,),
    reference="patina.tex.reference.blurred:sharpen",
    ranges=_ranges,
    tests=TestSpec(reference_tol=1e-4),
    doc="Unsharp mask: x + amount * (x - blur(x, radius)); boosts detail finer than radius "
        "(fraction of the tile width). Clamped to [0, 1] unless clamp is off.",
)
def sharpen(ctx, x, amount, radius, clamp): ...
