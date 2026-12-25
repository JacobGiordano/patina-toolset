"""auto_levels: stretch so the darkest and brightest few percent reach 0 and 1 (histogram passes)."""

from patina.core.registry import Float, GrayOrColor, Like, kernel, node
from patina.tex.nodes._histogram import KERNELS, histogram_levels

APPLY = kernel("auto_levels", "tone/auto_levels.wgsl", inputs={"src": GrayOrColor, "lv": "Color"},
               outputs={"dst": Like("src")})


def auto_levels_passes(plan):
    src = plan.input("x")
    lv = histogram_levels(plan, src, plan.params["low"], plan.params["high"])
    plan.dispatch(APPLY, inputs={"src": src, "lv": lv}, outputs={"dst": plan.output("out")},
                  label="auto_levels")


@node(
    "auto_levels", category="tone", version=1,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "low": Float(0.0, 0.5, default=0.01, doc="fraction of the values that end at 0 (0.01 = darkest 1 %)"),
        "high": Float(0.5, 1.0, default=0.99, doc="fraction of the values at or below 1 (0.99 = brightest 1 % clip)"),
    },
    tileable=True, res_stable=True,
    passes=auto_levels_passes, kernels=KERNELS + (APPLY,),
    reference="patina.tex.reference.histogram:auto_levels",
    ranges={"out": (0.0, 1.0)},
    doc="Stretches x to the full 0..1 range: the value below which a `low` fraction of the image lies "
        "becomes 0, the one below which a `high` fraction lies becomes 1 (clamped). Colour channels "
        "share one histogram, so hues keep their balance. Gray or Color; the output has the type of x.",
)
def auto_levels(ctx, x, low, high): ...
