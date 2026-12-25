"""bevel: height ramp from the edge of a mask inwards."""

from patina.core.registry import Enum, Gray, Length, TestSpec, Vec2, kernel, node
from patina.tex.nodes._spatial import JFA_KERNELS, emit_jfa

BEVEL_OUT = kernel("bevel_out", "distance/bevel_out.wgsl",
                   params=[("width", "f32"), ("profile", "u32")],
                   inputs={"seeds": Vec2}, outputs={"out": Gray})
PROFILES = ("linear", "smooth", "round")


def _passes(plan):
    seeds = emit_jfa(plan, plan.input("mask"), True, "bevel_jfa")
    plan.dispatch(BEVEL_OUT, params={"width": plan.params["width"],
                                     "profile": PROFILES.index(plan.params["profile"])},
                  inputs={"seeds": seeds}, outputs={"out": plan.output("out")}, label="bevel_out")


@node(
    "bevel", category="height", version=1,
    inputs={"mask": Gray},
    outputs={"out": Gray}, default_output="out",
    params={
        "width": Length(0.0, 0.25, default=0.02,
                        doc="how far in from the mask edge the ramp reaches full height, as a "
                            "fraction of the tile width"),
        "profile": Enum(*PROFILES, default="linear",
                        doc="shape of the ramp: linear (chamfer), smooth (S-curve), round "
                            "(quarter circle, a rounded edge)"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    passes=_passes, kernels=JFA_KERNELS + (BEVEL_OUT,),
    reference="patina.tex.reference.jfa:bevel",
    ranges={"out": (0.0, 1.0)},
    # res_tol: the mask is thresholded per texel, so at 512 each edge sits up to half a texel
    # off; with the default width (10 texels at 512) that moves the ramp by up to 5% along
    # every edge (0.0104 mean measured on the resolution input).
    tests=TestSpec(res_tol=0.015),
    doc="Turns a mask (shapes where mask >= 0.5) into a height: 0 outside, rising over width "
        "(fraction of the tile width) from the shape's edge to 1 inside, with a linear, smooth "
        "or round profile. Wrapped.",
)
def bevel(ctx, mask, width, profile): ...
