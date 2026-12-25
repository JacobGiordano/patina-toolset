"""sewn_seam: cloth or leather sewn together along straight seams. Reference and full description: patina/tex/reference/sewn_seam.py."""

from patina.core.registry import Enum, Float, Gray, Id, Int, Length, Seed, TestSpec, node
from patina.tex.reference.sewn_seam import KINDS


@node(
    "sewn_seam", category="pattern", version=1,
    outputs={"height": Gray, "thread": Gray, "band": Gray, "line": Gray, "id": Id}, default_output="height",
    params={
        "count": Int(1, 32, default=1, doc="seams per tile, evenly apart"),
        "at": Float(0.0, 1.0, default=0.5, doc="where the first one lies across the tile"),
        "direction": Enum("across", "down", default="across", doc="across: the seams run from left to right, down: from top to bottom"),
        "kind": Enum(*KINDS, default="lap",
                     doc="lap: one cloth laid over the next (tarpaulin, awning, boat cover); felled: a flat band with both edges tucked in (jeans, tent, "
                         "sail); piping: a round cord between two cloths (sofa, car seat, bag); butt: edge to edge in a groove (leather, carpet, glove)"),
        "width": Length(0.001, 0.2, default=0.03, doc="width of the overlap, the band or the cord, fraction of the tile width (15 mm of a 1 m tile = 0.015)"),
        "rows": Int(0, 4, default=2, doc="rows of stitches: on the band, or beside the cord; 0 = sewn from the inside, no thread to see"),
        "stitch": Length(0.001, 0.2, default=0.012, doc="from one stitch to the next, fraction of the tile width: 2.5-3 mm in clothes, 4-6 mm in tarpaulin and "
                                                        "leather"),
        "thread": Length(0.0002, 0.05, default=0.004, doc="thickness of the thread, fraction of the tile width: 0.4 mm in shirts, 0.7 mm in jeans, 1 mm in leather"),
        "pucker": Float(0.0, 1.0, default=0.4, doc="how tight the thread is drawn: it sinks in and gathers the cloth into short waves across the seam. 0 = "
                                                   "pressed flat, 0.4 = jeans, 1 = shrunk in the wash"),
        "rough": Float(0.0, 1.0, default=0.4, doc="0 = a ruled seam with equal stitches, 0.4 = by machine, 1 = by hand: it wanders, stitches differ in length and lean"),
        "worn": Float(0.0, 1.0, default=0.0, doc="stitches torn out, in patches; their holes stay"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    wgsl="pattern/sewn_seam.wgsl", entry="main", reference="patina.tex.reference.sewn_seam:sewn_seam",
    ranges={"height": (0.0, 1.0), "thread": (0.0, 1.0), "band": (0.0, 1.0), "line": (0.0, 1.0)},
    tests=TestSpec(
        # the loose fibres sit at positions along the seam of up to a few thousand tufts: f32 holds them to 1e-4 of a tuft
        reference_tol=1e-3,
        # more seams than that leave a few texels per stitch row at 512 px
        res_limits={"count": 4},
        # at 512 px a thread is two texels wide and its mask one sample per texel. Measured, the worst case of each: thread 0.0035
        # (0.0069 with four seams), line 0.0020; their means stay the same to 5e-4
        res_tol_outputs={"thread": 0.012, "line": 0.004},
        skip=("seam",),
        skip_reason="a few sharp stitches, one of which may end on the image border, on a flat cloth: the step there is larger than the mean "
                    "step the check compares with; tests/test_cloth.py checks the wrap against the largest steps"),
    doc="Cloth, canvas or leather sewn together: an overlap, a flat-felled band, a cord or two edges, with rows of twisted, slightly slanted stitches that draw "
        "the cloth in. height: 0.4 = the cloth beside the seam, an edge is 0.3 thick, a thread 0.25: add it as cloth + (s.height - 0.4) * 0.1. thread: "
        "mask of the stitches (own colour, a little gloss). band: mask of the overlap or the cord, which rubs pale first. line: edges, grooves and needle "
        "holes, where dirt settles. id: one per piece of cloth between two seams, for its own shade (needs count > 1).",
)
def sewn_seam(ctx, count, at, direction, kind, width, rows, stitch, thread, pucker, rough, worn, seed): ...
