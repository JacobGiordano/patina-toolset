"""bricks: a brick wall, brick by brick. Reference and full description: patina/tex/reference/bricks.py."""

from patina.core.registry import Color, Enum, FieldHandle, Float, Gray, Id, IntVec2Param, Length, Seed, TestSpec, Vec2, kernel, node
from patina.tex.nodes._spatial import BLUR_KERNELS, JFA_KERNELS, emit_blur
from patina.tex.nodes.masonry import BOX
from patina.tex.nodes.stone_faces import MARK, emit_near

BONDS = ("running", "third", "flemish", "english", "stack", "common", "wild")
SHAPE = ("joint", "variety", "chips", "torn", "creased", "pits", "spots", "spalled", "worn", "recess", "seed")
F = lambda *names: [(n, "u32" if n == "seed" else "f32") for n in names]
FACE = kernel("bricks_face", "pattern/bricks_face.wgsl", params=[("count", "vec2<i32>"), ("bond", "u32"), ("given", "u32"), ("size", "f32"), *F(*SHAPE)],
              inputs={"pieces": Id, "near": Vec2, "reach": Color}, outputs={"dst": Color, "more": Color, "grain": Color, "number": Id})
MASK = kernel("bricks_mask", "pattern/bricks_mask.wgsl", params=[("size", "f32")], inputs={"src": Color}, outputs={"dst": Color})
OUTPUTS = {"height": Gray, "id": Id, "piece": Id, "brick": Gray, "tone": Gray, "core": Gray, "band": Gray, "spots": Gray, "holes": Gray, "chip": Gray, "film": Gray, "mottle": Gray, "speck": Gray}
BED = kernel("bricks_bed", "pattern/bricks_bed.wgsl", params=[("size", "f32"), ("f", "i32"), *F("recess", "hollow", "smear", "aged", "seed")],
             inputs={"src": Color, "more": Color, "grain": Color, "number": Id, "wide": Color, "tight": Color}, outputs=OUTPUTS)


def bricks_passes(plan):
    p, pieces = plan.params, plan.input("id")
    none = lambda n, t: FieldHandle("dummy", n, t, (1, 1))
    near, reach = emit_near(plan, pieces) if pieces else (none("near", Vec2), none("reach", Color))
    size = p["size"] if pieces else plan.ctx.size[1] / p["count"][1]                       # a course, texels
    raw, more, grain, number, mask, wide, tight = plan.temp(Color), plan.temp(Color), plan.temp(Color), plan.temp(Id), plan.temp(Color), plan.temp(Color), plan.temp(Color)
    plan.dispatch(FACE, params={"count": tuple(p["count"]), "bond": BONDS.index(p["bond"]), "given": int(bool(pieces)), "size": size, **{n: p[n] for n in SHAPE}},
                  inputs={"pieces": pieces or none("pieces", Id), "near": near, "reach": reach}, outputs={"dst": raw, "more": more, "grain": grain, "number": number}, label="bricks_face")
    plan.dispatch(MASK, params={"size": size}, inputs={"src": raw}, outputs={"dst": mask}, label="bricks_mask")
    emit_blur(plan, mask, wide, 0.32 * size / 7, "bricks_wide")
    emit_blur(plan, mask, tight, 0.12 * size / 7, "bricks_tight")
    plan.dispatch(BED, params={"size": size, "f": max(round(plan.ctx.size[0] / size), 1), **{n: p[n] for n in ("recess", "hollow", "smear", "aged", "seed")}},
                  inputs={"src": raw, "more": more, "grain": grain, "number": number, "wide": wide, "tight": tight}, outputs={n: plan.output(n) for n in OUTPUTS}, label="bricks_bed")


@node(
    "bricks", category="pattern", version=1,
    optional_inputs={"id": Id},
    outputs=OUTPUTS, default_output="height",
    params={
        "count": IntVec2Param(1, 64, default=(8, 24), doc="bricks per course and courses per tile; flemish and wild: pairs of a long and a short one. Not used with id="),
        "bond": Enum(*BONDS, default="running", doc="how they are laid"),
        "size": Length(0.005, 0.5, default=0.06, doc="only with id=: height of a course (brick and joint), fraction of the tile width"),
        "joint": Length(0.0, 0.1, default=0.006, doc="width of the joints, fraction of the tile width (12 mm on a 2 m tile = 0.006). With id= pieces that leave gaps: 0"),
        "variety": Float(0.0, 1.0, default=0.6, doc="how much one brick differs from the next, in everything: 0 = one mould, 0.5 = factory bricks, 1 = salvaged from many houses"),
        "chips": Float(0.0, 1.0, default=0.35, doc="pieces off edges and corners: a few on some bricks"),
        "torn": Float(0.0, 1.0, default=0.0, doc="drag-faced (rustic, wire-cut) bricks: skin lifted in scabs"),
        "creased": Float(0.0, 1.0, default=0.0, doc="hand-moulded bricks: folds of the clay"),
        "pits": Float(0.0, 1.0, default=0.3, doc="small holes, many on a few bricks"),
        "spots": Float(0.0, 1.0, default=0.0, doc="iron that melted in the kiln: dark ragged blots, most of them in the smoky middle"),
        "spalled": Float(0.0, 1.0, default=0.0, doc="share of the bricks that lost their skin to frost"),
        "worn": Float(0.0, 1.0, default=0.05, doc="rounded edges and corners: 0.4 = a century of weather"),
        "recess": Float(-0.5, 2.0, default=0.35, doc="how far the mortar lies behind the bricks, about cm"),
        "hollow": Float(0.0, 1.0, default=0.4, doc="how hollow the joint was struck: 0 = flat"),
        "smear": Float(0.0, 1.0, default=0.1, doc="mortar left on the bricks: 0 = clean, 0.5 = sloppy, 1 = daubed over"),
        "aged": Float(0.0, 1.0, default=0.3, doc="mortar washed out and holed"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    passes=bricks_passes, kernels=BLUR_KERNELS + JFA_KERNELS + (MARK, BOX, FACE, MASK, BED),
    reference="patina.tex.reference.bricks:bricks",
    ranges={n: (0.0, 1.0) for n in OUTPUTS if OUTPUTS[n] is Gray and n != "height"},
    tests=TestSpec(
        reference_tol=2e-3, reference_id_share=2e-3,
        # sand, blots and film are finer than a texel at 512 with 24 courses; tests/test_brick_walls.py holds large bricks to much less
        res_tol_outputs={"height": 0.0045, "brick": 0.09, "core": 0.01, "tone": 0.055, "spots": 0.063, "holes": 0.115, "chip": 0.021, "film": 0.086, "mottle": 0.053, "speck": 0.057},
        skip=("roll",), skip_reason="mortar, stains and sand are anchored to the tile, so rolling the id is not meant to roll them"),
    doc="A brick wall, brick by brick: modern, rustic, hand-made, salvaged. Laid in a bond, or on the bricks patina measure --rows bricks found in a picture (id=, size= the height "
        "of a course). Most bricks are ordinary and a few are not: rough, chipped, overburnt. Mortar clings to them, sandy where its skin has washed off, and fills what broke off. "
        "height / 7 = 1 cm on a wall of ordinary bricks: relief = size, or 1 / courses. The colours are yours, the masks say where: clay * 2 * mix(dark, pale, b.mottle), the same with "
        "b.speck; mix(clay, smoke, b.core), b.band (where other bricks lay across in the kiln), b.spots (melted iron, nearly black), b.chip (fresh clay), b.film (mortar left on "
        "the brick: mix(clay, mortar, 0.5 * b.film)); then both times 0.5 + b.tone, and mix(mortar, clay, b.brick). piece is the number of the brick, also in the joint beside it: "
        "tile_random(b.piece) gives each its own colour. patina start bricks PICTURE does all of this from a photo.",
)
def bricks(ctx, id, count, bond, size, joint, variety, chips, torn, creased, pits, spots, spalled, worn, recess, hollow, smear, aged, seed): ...
