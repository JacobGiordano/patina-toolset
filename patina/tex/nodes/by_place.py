"""by_place: a coarse table of values or colours spread over the tile. Reference and full description:
patina/tex/reference/by_place.py."""

from patina.core.registry import Color, Enum, Float, Gray, GridText, Seed, TestSpec, kernel, node
from patina.tex.reference.by_place import shape, table

WRAP = ("none", "x", "y", "both")
OUTPUTS = {"value": Gray, "color": Color}

BY_PLACE_K = kernel("by_place_k", "pattern/by_place.wgsl",
                    params=[("cells", "vec2<i32>"), ("wrap", "u32"), ("soft", "f32"), ("ragged", "f32"), ("seed", "u32")],
                    outputs=OUTPUTS, table="vec4<f32>")


def by_place_passes(plan):
    p = plan.params
    plan.dispatch(BY_PLACE_K, params={"cells": shape(p["values"]), "wrap": WRAP.index(p["wrap"]), "soft": p["soft"], "ragged": p["ragged"], "seed": p["seed"]},
                  outputs={n: plan.output(n) for n in OUTPUTS}, table=table(plan.ctx, p), label="by_place")


@node(
    "by_place", category="pattern", version=1,
    outputs=OUTPUTS, default_output="value",
    params={
        "values": GridText("0.2 0.5 0.9\n0.6 0.3 0.4\n0.8 0.7 0.1",
                           doc="text in triple quotes, one line per row, top row first: numbers with blanks between them, or #rrggbb colours, or x and two "
                               "hex digits per cell (what patina measure writes)"),
        "kind": Enum("value", "brightness", default="value",
                     doc="value: numbers 0 to 1, taken as they are (shares, masks). brightness: 0 to 255 as a picture stores it, turned into linear light"),
        "soft": Float(0.0, 1.0, default=1.0, doc="how gradual the change from one cell to the next is: 1 = all the way, 0 = hard steps"),
        "ragged": Float(0.0, 2.0, default=0.4, doc="how far the borders wander, in cells: 0 = exactly the grid (parts of a machine), 0.4 = natural, 1 = torn"),
        "wrap": Enum(*WRAP, default="both", doc="which way the table goes round: both = a tile, x = a strip that repeats sideways, none = an atlas"),
        "seed": Seed(),
    },
    tileable=False, res_stable=True,
    passes=by_place_passes, kernels=(BY_PLACE_K,),
    reference="patina.tex.reference.by_place:by_place",
    ranges={"value": (0.0, 1.0)},
    tests=TestSpec(reference_tol=2e-3),
    doc="Values or colours by place: a coarse table (up to 96 x 96 cells) spread over the tile, with borders that wander, so the grid does not show. "
        "How bright, how dirty, how worn, how overgrown each area is, as measured from an original by patina measure or written by hand. "
        "Multiply a colour with it, or give it to density=, amount=, mask= of other nodes. It holds large areas only; the detail is made by the other nodes.",
)
def by_place(ctx, values, kind, soft, ragged, wrap, seed): ...
