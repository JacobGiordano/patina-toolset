"""masonry: brick and stone walls that were laid by hand and have aged. Reference and full description:
patina/tex/reference/masonry.py."""

from patina.core.registry import (Color, Enum, FieldHandle, Float, Gray, Id, IntVec2Param, Length, Seed, TestSpec, Vec2, kernel,
                                  node)
from patina.tex.nodes._spatial import BLUR_KERNELS, EXPOSURE, JFA_KERNELS, emit_blur, emit_exposure, emit_jfa
from patina.tex.nodes.tiles import ALIGN_ORIGIN, align_param
from patina.tex.reference.masonry import BED_RADII, EXPOSURE_STEPS, ROUNDS, STYLES, box_steps, cells, unit_length

OUTPUTS = {"height": Gray, "id": Id, "gap": Gray, "damage": Gray, "film": Gray, "tone": Gray, "uv": Vec2,
           "units": Gray, "mortar": Gray, "pits": Gray}
SHAPE = ("row_offset", "course_var", "length_var", "gap", "rounding", "uneven", "wear", "height_var", "seed")

LAY = kernel("masonry_lay", "pattern/masonry_lay.wgsl",
             params=[("count", "vec2<i32>"), ("style", "u32"), ("origin", "f32"), ("row_offset", "f32"),
                     ("course_var", "f32"), ("length_var", "f32"), ("gap", "f32"), ("rounding", "f32"), ("uneven", "f32"),
                     ("wear", "f32"), ("height_var", "f32"), ("seed", "u32"), ("f", "i32"), ("c", "f32"), ("given", "u32"), ("has_back", "u32")],
             inputs={"pieces": Id, "near": Vec2, "reach": Color, "behind": Gray}, outputs={"geo": Color, "id": Id, "uv": Vec2})
FACE = kernel("masonry_face", "pattern/masonry_face.wgsl", params=[("wear", "f32"), ("seed", "u32"), ("f", "i32"), ("c", "f32"), ("style", "u32")],
              inputs={"worn": Gray, "geo": Color, "id": Id}, outputs={"dst": Color})
BED = kernel("masonry_bed", "pattern/masonry_bed.wgsl",
             params=[("mortar", "f32"), ("wear", "f32"), ("half_gap", "f32"), ("seed", "u32"), ("f", "i32"), ("style", "u32"), ("c", "f32")],
             inputs={"face": Color, "wide": Color, "tight": Color, "geo": Color, "id": Id},
             outputs={n: Gray for n in ("height", "units", "mortar", "gap", "damage", "film", "tone", "pits")}, neighbourhood=True)
MARK = kernel("masonry_mark", "pattern/masonry_mark.wgsl", inputs={"pieces": Id}, outputs={"mask": Gray, "box": Color}, neighbourhood=True)
BOX = kernel("masonry_box", "pattern/masonry_box.wgsl", params=[("step", "i32")], inputs={"pieces": Id, "src": Color},
             outputs={"dst": Color}, neighbourhood=True)
PICK_R = kernel("masonry_pick", "pattern/masonry_pick.wgsl", inputs={"geo": Color}, outputs={"dst": Gray})


def emit_measure(plan, pieces):
    """(nearest border texel, reach to the left, up, right and down) of the pieces of an Id field."""
    mask, a, b = plan.temp(Gray), plan.temp(Color), plan.temp(Color)
    plan.dispatch(MARK, inputs={"pieces": pieces}, outputs={"mask": mask, "box": a}, label="masonry_mark")
    for step in box_steps(max(plan.ctx.size)):
        plan.dispatch(BOX, params={"step": step}, inputs={"pieces": pieces, "src": a}, outputs={"dst": b}, label=f"masonry_box_{step}")
        a, b = b, a
    return emit_jfa(plan, mask, seed_off=False, label="masonry_near"), a


def masonry_passes(plan):
    p = plan.params
    c, f = unit_length(p, plan.ctx.size), cells(p, plan.ctx.size)
    geo, ident, pieces = plan.temp(Color), plan.output("id"), plan.input("id")
    back = plan.input("back")
    near, reach = emit_measure(plan, pieces) if pieces else (FieldHandle("dummy", n, t, (1, 1)) for n, t in (("near", Vec2), ("reach", Color)))
    plan.dispatch(LAY, params={"count": tuple(p["count"]), "style": STYLES.index(p["style"]),
                               "origin": ALIGN_ORIGIN[p["align"]], "f": f, "c": c, "given": int(bool(pieces)), "has_back": int(bool(back)), **{n: p[n] for n in SHAPE}},
                  inputs={"pieces": pieces or FieldHandle("dummy", "pieces", Id, (1, 1)), "near": near, "reach": reach, "behind": back or FieldHandle("dummy", "behind", Gray, (1, 1))},
                  outputs={"geo": geo, "id": ident, "uv": plan.output("uv")}, label="masonry_lay")
    h = plan.temp(Gray)
    plan.dispatch(PICK_R, inputs={"geo": geo}, outputs={"dst": h}, label="masonry_pick")
    h = emit_exposure(plan, h, geo, [(r * c, k) for r, k in EXPOSURE_STEPS] * ROUNDS, "masonry_wear")
    face, wide, tight = (plan.temp(Color) for _ in range(3))
    plan.dispatch(FACE, params={"wear": p["wear"], "seed": p["seed"], "f": f, "c": c, "style": STYLES.index(p["style"])},
                  inputs={"worn": h, "geo": geo, "id": ident},
                  outputs={"dst": face}, label="masonry_face")
    for out, radius in zip((wide, tight), BED_RADII):
        emit_blur(plan, face, out, radius * c, "masonry_around")
    plan.dispatch(BED, params={"mortar": p["mortar"], "wear": p["wear"], "half_gap": 0.5 * p["gap"] / c, "seed": p["seed"], "f": f,
                               "style": STYLES.index(p["style"]), "c": c},
                  inputs={"face": face, "wide": wide, "tight": tight, "geo": geo, "id": ident},
                  outputs={n: plan.output(n) for n in BED.outputs}, label="masonry_bed")


@node(
    "masonry", category="pattern", version=8,
    optional_inputs={"id": Id, "back": Gray},
    outputs=OUTPUTS, default_output="height",
    params={
        "count": IntVec2Param(1, 64, default=(6, 14),
                              doc="units per course (on average) and courses per tile; rubble: stones across and down"),
        "style": Enum(*STYLES, default="coursed",
                      doc="coursed: bricks, blocks and ashlar in courses; rubble: rounded field stones of mixed sizes"),
        "wear": Float(0.0, 1.0, default=0.45,
                      doc="age: broken corners, torn edges, dents, lost skin, crumbling mortar. 0.1 = new, "
                          "0.4 = decades old, 0.7 = ruin, 1 = falling apart. Most game walls need 0.4-0.8"),
        "mortar": Float(0.0, 1.0, default=0.55,
                        doc="how full the joints are: 0.2 = raked out, deep shadows, 0.55 = normal, 0.7 = nearly "
                            "flush and a few units smeared over, 0.95 = most of the wall under mortar"),
        "uneven": Float(0.0, 1.0, default=0.4,
                        doc="how crookedly the units were laid: each is a little too small, shifted, turned and tilted "
                            "(0 = laser-cut, 0.4 = normal bricklaying, 1 = rough)"),
        "gap": Length(0.0, 0.05, default=0.008,
                      doc="width of the joints, fraction of the tile width (10 mm on a 1.5 m tile = 0.007)"),
        "rounding": Length(0.0, 0.05, default=0.002,
                           doc="rounded arris and corners, fraction of the tile width (0.001 = brick, 0.01 = worn stone)"),
        "course_var": Float(0.0, 0.8, default=0.0,
                            doc="how much the course heights differ (0 = bricks, 0.3-0.5 = old stone walls)"),
        "length_var": Float(0.0, 0.9, default=0.08,
                            doc="how much the unit lengths differ (0.05 = bricks, 0.5 = ashlar); rubble: how much the "
                                "stone sizes differ (0.6 = big and small mixed)"),
        "row_offset": Float(-0.5, 0.5, default=0.5, doc="coursed: shift of every other course in unit lengths"),
        "height_var": Float(0.0, 1.0, default=0.3, doc="how far some units stand out or lie back"),
        "align": align_param(),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    passes=masonry_passes, kernels=BLUR_KERNELS + JFA_KERNELS + (EXPOSURE, MARK, BOX, LAY, PICK_R, FACE, BED),
    reference="patina.tex.reference.masonry:masonry",
    ranges={"height": (0.0, 1.0), "gap": (0.0, 1.0), "damage": (0.0, 1.0), "film": (0.0, 1.0), "tone": (0.0, 1.0),
            "units": (0.0, 1.0), "mortar": (0.0, 1.0), "pits": (0.0, 1.0),
            "uv": (0.0, 1.0)},
    tests=TestSpec(
        # thresholds a twentieth wide on sums of 30 octaves of noise: a few ulp of a coordinate become 1e-3
        reference_tol=4e-3,
        # ragged outlines and crisp steps down to the texel, in 512 px renders on units 35 texels high. Worst mean difference
        # measured over the cases: gap 0.0215 (wear 1), damage 0.0214 (mortar 1), film 0.0157, all at most 7 % of the
        # output's own deviation and nearly without a bias (at most 0.004). height, units and mortar stay under 0.01.
        res_tol=0.024, res_rel_tol=0.09,
        # holes and blisters 1-5 texels wide at 512 px: a point sample against the mean of 16. 0.0238 measured, bias 0.0001
        res_tol_outputs={"pits": 0.027, "tone": 0.02, "gap": 0.03, "mortar": 0.0045},      # holes, burnt spots and slanted chips one texel wide at 512
        skip=("seam", "roll"),
        skip_reason="roll: chips and grain are anchored to the tile, so rolling the id is not meant to roll them; seam: one line of "
                    "texels crosses about ten joints, so a border that crosses one more reads as a seam; "
                    "tests/test_wear_kit.py compares the border with every other line at 512 px",
        fuzz_overrides={"count": lambda rng: tuple(int(v) for v in rng.integers(2, 12, 2)),
                        "gap": lambda rng: float(rng.uniform(0.002, 0.02))}),
    doc="An old wall, unit by unit: use it for any block or stone wall that is not brand new; brick walls are bricks. Every unit is laid "
        "a little off, stiff and with straight edges that are broken in single places, with its own chips, dips, pits and dark blisters; the mortar is a second, sandy surface "
        "that sags between the units, is smeared over a few of them and has come away from others in narrow, really deep gaps, so no two joints are alike. height: both together "
        "(relief of about 0.4 / courses fits; units, mortar: each surface alone). gap: mask of the mortar. film: dirt and lime "
        "on the faces, a rim round every unit and patches: a dull layer, mask film * 0.7. pits: holes, blisters and cracks: "
        "darken them. damage: broken places (fresh, paler or darker) and worn mortar. tone: 0..1 for the colour ramp (own "
        "shade of each unit, drift over the wall, blotches inside). id, uv as tiles: vary the hue as well with "
        "tile_random(m.id), and give each unit its own fine_detail(id=m.id). id=: any pieces that another node laid out (the cut "
        "stones of recess, hex, worley or tiles ids, a pick of them) instead of courses; they get the same joints, broken edges and "
        "faces, count then says how many such pieces would fill the tile, 0 is no piece. Join plans with mix_id: pieces in one plane belong in one masonry, or the joint between them is cut in half. back=: how far a piece lies behind the front, in units of height (0.2 = 1/5 of its range); the mortar slopes from one to the next. "
        "For new, regular work (tiled bathrooms) take tiles. Do not warp it: units stay straight, their edges have their chips already.",
)
def masonry(ctx, id, back, count, style, wear, mortar, uneven, gap, rounding, course_var, length_var, row_offset, height_var, align,
            seed): ...
