"""edge_detect: bands along the edges of shapes (morphological gradient)."""

from patina.core.registry import GrayOrColor, Length, Like, node
from patina.tex.nodes._spatial import MORPH_KERNELS, MORPH_SUB, emit_morph


def _passes(plan):
    x = plan.input("x")
    r = 0.5 * plan.params["width"]
    hi, lo = plan.temp(x.type), plan.temp(x.type)
    emit_morph(plan, x, hi, r, "max", "edge_dilate")
    emit_morph(plan, x, lo, r, "min", "edge_erode")
    plan.dispatch(MORPH_SUB, inputs={"a": hi, "b": lo}, outputs={"dst": plan.output("out")},
                  label="edge_sub")


@node(
    "edge_detect", category="filter", version=1,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "width": Length(0.0, 0.1, default=0.006,
                        doc="width of the edge band as a fraction of the tile width (half on "
                            "each side of the edge)"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    passes=_passes, kernels=MORPH_KERNELS + (MORPH_SUB,),
    reference="patina.tex.reference.morph:edge_detect",
    ranges={"out": (0.0, 1.0)},
    doc="Finds edges: bright bands of the given width (fraction of the tile width) where the "
        "input changes, dark in flat areas. It is dilate minus erode with radius width / 2, so "
        "a hard 0/1 mask gives clean outlines of constant width.",
)
def edge_detect(ctx, x, width): ...
