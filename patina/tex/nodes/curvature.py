"""curvature: convex / concave masks from a multi-scale Laplacian of the height."""

from patina.core.registry import Float, Gray, Length, TestSpec, kernel, node
from patina.tex.nodes._spatial import BLUR_KERNELS, blur_shift_tol, emit_blur
from patina.tex.reference.blurred import curvature_sigmas

CURV_COMBINE = kernel("curvature_combine", "height/curvature_combine.wgsl",
                      params=[("strength", "f32")],
                      inputs={"h": Gray, "b0": Gray, "b1": Gray, "b2": Gray},
                      outputs={"convex": Gray, "concave": Gray, "signed": Gray})


def _passes(plan):
    h = plan.input("height")
    bs = []
    for i, s in enumerate(curvature_sigmas(plan.params["radius"])):
        b = plan.temp(Gray)
        emit_blur(plan, h, b, s, f"curv_blur{i}")
        bs.append(b)
    plan.dispatch(CURV_COMBINE, params={"strength": plan.params["strength"]},
                  inputs={"h": h, "b0": bs[0], "b1": bs[1], "b2": bs[2]},
                  outputs={n: plan.output(n) for n in ("convex", "concave", "signed")},
                  label="curvature")


def _roll_tol(params, size, shift):
    e = sum(blur_shift_tol(s, size, shift) * (2 ** i)
            for i, s in enumerate(curvature_sigmas(params["radius"]))) / 3.0
    return max(1e-4, float(params["strength"]) * e)


@node(
    "curvature", category="height", version=1,
    inputs={"height": Gray},
    outputs={"convex": Gray, "concave": Gray, "signed": Gray}, default_output="signed",
    params={
        "radius": Length(0.002, 0.1, default=0.01,
                         doc="largest feature size it responds to, as a fraction of the tile "
                             "width (it also looks at radius / 2 and radius / 4)"),
        "strength": Float(0.0, 100.0, default=20.0,
                          doc="gain; raise it until the ridges you want reach white in convex"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    passes=_passes, kernels=BLUR_KERNELS + (CURV_COMBINE,),
    reference="patina.tex.reference.blurred:curvature",
    ranges={"convex": (0.0, 1.0), "concave": (0.0, 1.0), "signed": (0.0, 1.0)},
    # res_tol: the outputs are strength x (h - blur(h)) summed with weights 1, 2, 4, so the
    # difference between 512 point samples and 2048 box averages of the input (about 0.0014
    # on the 16-32-cycle test input) arrives multiplied by up to strength x 7/3; measured
    # 0.0012 per unit of strength (0.020 at the default 20, 0.030 at radius 0.1).
    tests=TestSpec(reference_tol=1e-4, roll_tol=_roll_tol, res_tol=0.04,
                   # strength is a gain, not a length: at its top end the check only measures
                   # the input's sampling difference times 100; the radius is still checked at its max.
                   res_limits={"strength": 20.0}),
    doc="Curvature of a height field at three scales (radius, /2, /4). signed: 0.5 flat, "
        "brighter on ridges and bumps, darker in creases; convex: ridges only (for edge wear); "
        "concave: creases only (for dirt).",
)
def curvature(ctx, height, radius, strength): ...
