"""tufted: a padded cover held down by buttons. Reference and full description: patina/tex/reference/tufted.py."""

from patina.core.registry import Enum, Float, Gray, IntVec2Param, Length, Seed, TestSpec, Vec2, node
from patina.tex.reference.tufted import PATTERNS


@node(
    "tufted", category="pattern", version=2,
    outputs={"height": Gray, "button": Gray, "cord": Gray, "line": Gray, "rub": Gray, "pull": Vec2}, default_output="height",
    params={
        "count": IntVec2Param(1, 32, default=(3, 4), doc="buttons per tile across and down (diamond: an even number of rows, 3 becomes 4)"),
        "pattern": Enum(*PATTERNS, default="diamond", doc="diamond: every second row half a step aside (chesterfield, headboard); square: straight rows (car seat, mattress, bench)"),
        "button": Length(0.0, 0.3, default=0.065, doc="diameter of the buttons, fraction of the tile width; 0 = none, only the thread pulls (mattress, quilt); never more than fits between them"),
        "sunk": Float(0.0, 1.0, default=0.5, doc="0 = the buttons stand out of their dent (car seat), 1 = they sit deep in it (soft sofa)"),
        "plump": Float(0.0, 1.0, default=0.6, doc="0 = thin hard padding, a small dent at each button; 0.6 = sofa; 1 = pillows between the buttons"),
        "pleat": Float(0.0, 1.0, default=0.6, doc="how deep the spare cloth is tucked in between the buttons; 0 = no folds"),
        "cord": Length(0.0, 0.1, default=0.0, doc="a cord (piping) sewn in between the buttons instead of the tucks: its thickness, fraction of the tile width (0.015); 0 = none. One panel lies higher beside it, the other lower; it runs in thinner under the buttons"),
        "wrinkle": Float(0.0, 1.0, default=0.5, doc="short creases that run from the buttons: 0 = stretched tight, 0.5 = sofa, 1 = loose, old"),
        "uneven": Float(0.0, 1.0, default=0.5, doc="0 = by machine, 1 = by hand and sat on for years: buttons off their place and deeper or less deep, bent folds, lumpy padding"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    wgsl="pattern/tufted.wgsl", entry="main", reference="patina.tex.reference.tufted:tufted",
    ranges={"height": (0.0, 1.0), "button": (0.0, 1.0), "cord": (0.0, 1.0), "line": (0.0, 1.0), "rub": (0.0, 1.0), "pull": (-1.0, 1.0)},
    tests=TestSpec(reference_tol=1e-3),
    doc="Buttoned upholstery: a sofa, a headboard, a car seat, a padded door, a mattress. Buttons pull dents into the padding, the spare cloth is tucked in along lines "
        "from button to button (or a cord is sewn in), and short creases run out from the buttons. height: 1 = the top of the padding, 0 = beside the deepest button; "
        "relief is the real depth: 0.1 for a deep sofa, 0.04 for a car seat. button, cord: masks. line: the gap around the buttons, the tucks, the sides of the cord, where "
        "dust and crumbs lie. rub: where the cloth is stretched and rubbed, around the buttons and on the folds, broken up: paler, shinier or worn there. pull: "
        "draws the cloth's own pattern along: warp(cloth, by=t.pull, amount=0.2).",
)
def tufted(ctx, count, pattern, button, sunk, plump, pleat, cord, wrinkle, uneven, seed): ...
