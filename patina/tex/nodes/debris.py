"""debris: sticks, split wood and chips that lie on each other. Reference and full description: patina/tex/reference/debris.py."""

import math

from patina.core.registry import Color, FieldHandle, Float, Gray, Id, Length, Seed, TestSpec, Vec2, kernel, node
from patina.tex.reference.debris import sizes

SIZE = kernel(
    "debris_size", "pattern/debris.wgsl",
    params=[("size", "f32"), ("radius", "f32"), ("wide", "f32"), ("share", "f32"), ("angle", "f32"), ("stray", "f32"), ("bend", "f32"), ("torn", "f32"),
            ("chipped", "f32"), ("split", "f32"), ("chips", "f32"), ("patchy", "f32"), ("cells", "i32"), ("tries", "u32"), ("first", "u32"), ("level", "u32"), ("seed", "u32"),
            ("has_density", "u32")],
    inputs={"state": Color, "more": Color, "ident": Id, "density": Gray}, outputs={"next": Color, "rest": Color, "number": Id}, neighbourhood=True)
OUT = {"height": Gray, "id": Id, "cover": Gray, "uv": Vec2, "grain": Gray, "crack": Gray, "end": Gray, "large": Gray, "tint": Gray}
LAST = kernel("debris_out", "pattern/debris_out.wgsl", params=[("size", "f32")], inputs={"state": Color, "more": Color, "ident": Id}, outputs=OUT)
START = kernel("debris_start", "pattern/debris_start.wgsl", params=[("size", "f32"), ("has_ground", "u32")], inputs={"ground": Gray},
               outputs={"next": Color, "rest": Color, "number": Id})


def debris_passes(plan):
    p, w = plan.params, plan.ctx.size[0]
    dummy = FieldHandle("dummy", "none", Gray, (1, 1))
    ground, density, size = plan.input("ground"), plan.input("density"), p["size"] / w
    a, b = ((plan.temp(Color), plan.temp(Color), plan.temp(Id)) for _ in range(2))
    plan.dispatch(START, params={"size": size, "has_ground": int(ground is not None)}, inputs={"ground": ground or dummy},
                  outputs=dict(zip(START.outputs, a)), label="debris_start")
    for level in sizes(size, p["smallest"] / w, p["wide"], p["amount"], p["small"], w):
        plan.dispatch(SIZE, params={**level, "size": size, "angle": math.radians(p["angle"]), "has_density": int(density is not None),
                                    **{n: p[n] for n in ("wide", "stray", "bend", "torn", "chipped", "split", "chips", "patchy", "seed")}},
                      inputs={**dict(zip(("state", "more", "ident"), a)), "density": density or dummy},
                      outputs=dict(zip(SIZE.outputs, b)), label="debris_size")
        a, b = b, a
    plan.dispatch(LAST, params={"size": size}, inputs=dict(zip(LAST.inputs, a)), outputs={n: plan.output(n) for n in OUT}, label="debris_out")


@node(
    "debris", category="pattern", version=1,
    optional_inputs={"density": Gray, "ground": Gray},
    outputs=OUT, default_output="height",
    params={
        "size": Length(0.01, 0.4, default=0.12, doc="half the length of the longest pieces, fraction of the tile width"),
        "smallest": Length(0.002, 0.4, default=0.006, doc="half the length of the smallest: every size between the two is there"),
        "wide": Float(0.01, 0.4, default=0.08, doc="how wide a piece is for its length: 0.03 = twigs, needles, 0.08 = sticks, 0.2 = split wood, bark"),
        "amount": Float(0.0, 2.0, default=1.0, doc="how much lies there: 0.2 = a few pieces, 1 = the ground shows in places, 2 = a thick heap"),
        "small": Float(0.0, 1.0, default=0.6, doc="how much small litter lies between and on the large pieces"),
        "split": Float(0.0, 1.0, default=0.35, doc="share of flat, split pieces; the others are round sticks"),
        "chips": Float(0.0, 1.0, default=0.25, doc="share of short, broad chips"),
        "angle": Float(0.0, 360.0, default=0.0, doc="the way the pieces lie, degrees: 0 = across, 90 = up; matters when stray is below 1"),
        "stray": Float(0.0, 1.0, default=1.0, doc="1 = every way, 0.2 = washed or raked into one direction"),
        "bend": Float(0.0, 1.0, default=0.25, doc="how crooked they are: 0 = straight laths, 0.25 = driftwood, 1 = twisted twigs"),
        "torn": Float(0.0, 2.0, default=0.8, doc="the ends: 0 = sawn, 0.8 = snapped, 2 = long splinters"),
        "chipped": Float(0.0, 1.0, default=0.35, doc="slivers split off the sides, flakes lifted out of the face: 0 = whole, 0.35 = weathered, 1 = chopped, shredded"),
        "patchy": Float(0.0, 1.0, default=0.5, doc="0 = spread evenly, 1 = heaps and bare places"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    passes=debris_passes, kernels=(START, SIZE, LAST), reference="patina.tex.reference.debris:debris",
    ranges={n: (0.0, 1.0) for n in ("cover", "grain", "crack", "end", "large", "tint")},
    tests=TestSpec(
        reference_tol=1e-3, reference_id_share=2e-3, reference_tie_share={n: 2e-3 for n in ("height", "cover", "uv", "grain", "crack", "end", "large", "tint")},     # two equally high
        # a coarse render leaves out the smallest litter and the finest fibres, and broken strands and flakes on pieces only a few texels wide; measured at 512 against 2048, the means stay the same
        res_tol_outputs={"height": 0.015, "cover": 0.17, "uv": 0.13, "grain": 0.10, "crack": 0.06, "end": 0.17, "large": 0.12, "tint": 0.11},
        skip=("roll",), skip_reason="the pieces lie at places of their own; density and ground only decide which are there and how high"),
    doc="Sticks, split wood and chips that lie on each other: driftwood, forest litter, wood chips, a pile of twigs, building waste, straw. Large ones rest "
        "on the high places of what is under them and bridge the gaps, small litter fills those, a few small ones lie on top. height: relief = size is true "
        "to scale. id: one per piece, 0 = the ground (tile_random, palette(id=) and fine_detail(id=): each piece its own colour). cover: 1 where a piece lies. "
        "uv: x along the piece, y across it. grain: fibres along the piece, 0..1, mean 0.5: colour * (0.35 + 1.1 * w.grain). crack: drying cracks (dark). end: "
        "1 at the broken ends and where flakes came off (paler, fresher). tint: 0..1, mean 0.5, colour that changes along each piece. large: length of the piece against size (large ones bleached, small ones dark and damp). density: 0..1, which "
        "pieces are there, always whole ones. ground: a height under the heap, in the unit of the output, the pieces lie on it (rocks: height * its relief / "
        "size). For blades, needles and leaves take plants, for stones rocks.",
)
def debris(ctx, density, ground, size, smallest, wide, amount, small, split, chips, angle, stray, bend, torn, chipped, patchy, seed): ...
