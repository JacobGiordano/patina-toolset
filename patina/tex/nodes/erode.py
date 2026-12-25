"""erode: grey-scale minimum over a disc (shrinks bright areas)."""

from patina.core.registry import GrayOrColor, Length, Like, node
from patina.tex.nodes._spatial import MORPH_KERNELS, emit_morph


def _passes(plan):
    emit_morph(plan, plan.input("x"), plan.output("out"), plan.params["radius"], "min", "erode")


@node(
    "erode", category="filter", version=1,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "radius": Length(0.0, 0.1, default=0.01,
                         doc="disc radius as a fraction of the tile width; bright shapes shrink "
                             "by this much"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    passes=_passes, kernels=MORPH_KERNELS,
    reference="patina.tex.reference.morph:erode",
    ranges={"out": (0.0, 1.0)},
    doc="Grey-scale erosion: each texel becomes the minimum over a disc of radius (fraction of "
        "the tile width), wrapped. Bright shapes shrink, dark gaps widen; erode(1 - x) = 1 - dilate(x).",
)
def erode(ctx, x, radius): ...
