"""recess: openings that are cut into a wall, or parts that stand out of it. Reference and full description:
patina/tex/reference/recess.py."""

import numpy as np

from patina.core.registry import (Bool, Enum, Float, Gray, Id, IntVec2Param, Length, Positions, Seed, TestSpec, Vec2,
                                  Vec2Param, kernel, node)

SHAPES = ("rect", "arch", "round")
OUTPUTS = {"depth": Gray, "mask": Gray, "surround": Gray, "sill": Gray, "block": Id, "id": Id, "uv": Vec2}

RECESS_K = kernel(
    "recess_k", "pattern/recess.wgsl",
    params=[("size", "vec2<f32>"), ("repeat", "vec2<i32>"), ("count", "i32"), ("shape", "u32"), ("rise", "f32"),
            ("uneven", "f32"), ("reveal", "f32"), ("surround", "f32"), ("sill", "f32"), ("stones", "f32"), ("wear", "f32"), ("raised", "u32"), ("seed", "u32")],
    outputs=OUTPUTS, table="f32")


def recess_passes(plan):
    p = plan.params
    w, h = plan.ctx.size
    plan.dispatch(RECESS_K, params={
        "size": (float(p["size"][0]) * w, float(p["size"][1]) * h), "repeat": tuple(p["repeat"]),
        "count": len(p["positions"]), "shape": SHAPES.index(p["shape"]),
        **{n: p[n] for n in ("rise", "uneven", "reveal", "surround", "sill", "stones", "wear", "seed")}, "raised": int(p["raised"])},
        outputs={n: plan.output(n) for n in OUTPUTS}, table=np.asarray(p["positions"], np.float32).ravel(), label="recess")


@node(
    "recess", category="pattern", version=5,
    outputs=OUTPUTS, default_output="depth",
    params={
        "positions": Positions(default=((0.5, 0.5),), min_len=1, max_len=64,
                               doc="the middles: a list of (x, y) in tile fractions, (0, 0) the top-left corner, +y down; "
                                   "with repeat, inside one cell"),
        "size": Vec2Param(0.0, 1.0, default=(0.2, 0.3),
                          doc="width and height, fractions of the tile; 1 = a band across the whole tile without ends"),
        "shape": Enum(*SHAPES, default="rect", doc="rect; arch: a rounded head, see rise; round: an ellipse"),
        "rise": Float(0.0, 1.0, default=1.0,
                      doc="arch: height of the arched head as a part of half the width (1 = semicircle, 0.25 = the flat "
                          "arch over old windows)"),
        "repeat": IntVec2Param(1, 32, default=(1, 1), doc="(nx, ny): the list in every cell of an nx x ny grid"),
        "uneven": Float(0.0, 1.0, default=0.3,
                        doc="how much the copies differ and how crooked they are: size, place, lean, edges that are not "
                            "straight (0 = machine-cut, 0.3 = built by hand, 0.7 = an old castle, 1 = a hole broken "
                            "through a wall)"),
        "reveal": Length(0.0, 0.1, default=0.004,
                         doc="how wide the slope from the face down to the back is (the side walls seen from the front), "
                             "fraction of the tile width; about 3 texels at the export size is as steep as a "
                             "displacement map can be"),
        "surround": Length(0.0, 0.2, default=0.0, doc="width of the band around it (dressed stones, a frame), 0 = none"),
        "sill": Length(0.0, 0.1, default=0.0, doc="height of a sill below it, a little wider than the opening, 0 = none"),
        "stones": Length(0.0, 0.3, default=0.0,
                         doc="surround and sill are cut stones about this long: wedges round an arch, long and short ones up the sides, a lintel "
                             "(a 30 cm stone on a 3 m wall = 0.1); without a surround the part itself is a stack of stones (a pillar). 0 = one piece"),
        "wear": Float(0.0, 1.0, default=0.4, doc="how broken the edges are: bites, chips, stretches rubbed round (0 = machine-cut, 0.4 = decades "
                                                "old, 1 = ruin)"),
        "raised": Bool(default=False, doc="it stands out of the wall (a pillar, a string course): the edges break off itself, not off the wall round it"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    passes=recess_passes, kernels=(RECESS_K,),
    reference="patina.tex.reference.recess:recess",
    ranges={n: (0.0, 1.0) for n in ("depth", "mask", "surround", "sill", "uv")},
    tests=TestSpec(
        reference_tol=4e-3,
        # a dozen random shapes, each a few lines on a row of 128 texels: the border row crossing one more reads as a
        # seam. tests/test_wear_kit.py puts openings on the border and compares them with the same ones inside
        skip=("seam",), skip_reason="few large shapes: tests/test_wear_kit.py checks openings on the border"),
    doc="Windows, arches, niches, doors, panels, cut into a wall with real depth, or, with add, parts that stand out: "
        "pillars, string courses, quoins, sills. Every copy has its own size, lean and crooked edges. depth: 0 on the "
        "wall's face, 1 at the back, sloping over reveal. mask: the opening. surround: the band around it. sill: the "
        "ledge below; with stones they are cut stones, going on round the corner into the opening: block is one id per stone, 0 elsewhere, and masonry(id=mix_id(wall ids, r.block, max(r.surround, r.sill, r.mask))) builds them together with the wall. "
        "uv: 0..1 inside, y down; id: one per copy, 0 outside. Give the depth its real size: with "
        "material(relief=0.01 / tile_size_in_metres, tile_size=...) one height unit is a centimetre. What lies at the back is "
        "another surface than the wall and gets a pattern of its own: wall m, a window 20 cm deep walled up with b is "
        "mix(m.height * 5, b.height * 5 - 20 * w.depth, w.mask), its ids mix_id(m.id, b.id, w.mask); a pillar 15 cm thick is "
        "+ 15 * p.depth. The wall's own height minus the depth lets its joints run on through the opening (W293).",
)
def recess(ctx, positions, size, shape, rise, repeat, uneven, reveal, surround, sill, stones, wear, raised, seed): ...
