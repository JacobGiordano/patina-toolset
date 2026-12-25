"""histogram_scan: a mask that covers a chosen fraction of the image, with adjustable softness."""

from patina.core.registry import Float, Gray, TestSpec, kernel, node
from patina.tex.nodes._histogram import KERNELS, histogram_levels

APPLY = kernel("histogram_scan", "tone/histogram_scan.wgsl", params=[("contrast", "f32")],
               inputs={"src": Gray, "lv": "Color"}, outputs={"dst": Gray})


def histogram_scan_passes(plan):
    src = plan.input("x")
    q = 1.0 - plan.params["position"]
    lv = histogram_levels(plan, src, q, q)
    plan.dispatch(APPLY, params={"contrast": plan.params["contrast"]}, inputs={"src": src, "lv": lv},
                  outputs={"dst": plan.output("out")}, label="histogram_scan")


@node(
    "histogram_scan", category="tone", version=1,
    inputs={"x": Gray},
    outputs={"out": Gray}, default_output="out",
    params={
        "position": Float(0.0, 1.0, default=0.5, doc="fraction of the image that ends up white (0.3 = 30 %)"),
        "contrast": Float(0.0, 1.0, default=0.8, doc="1 = hard edge; lower values give a softer ramp"),
    },
    tileable=True, res_stable=True,
    passes=histogram_scan_passes, kernels=KERNELS + (APPLY,),
    reference="patina.tex.reference.histogram:histogram_scan",
    ranges={"out": (0.0, 1.0)},
    # contrast=1 is a hard step (as threshold): the 2048 box average of an edge is grey, the 512
    # sample is 0 or 1, about 0.04 mean at the harness's 16-32 cycle input. Not a texel-size bug.
    tests=TestSpec(res_tol=0.05, res_rel_tol=0.4),
    doc="Turns x into a mask that covers about `position` of the image: the brightest part becomes "
        "white. contrast sets the edge, from a soft ramp (0) to a hard cut (1).",
)
def histogram_scan(ctx, x, position, contrast): ...
