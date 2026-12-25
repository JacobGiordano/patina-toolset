"""stone_faces: broken stone, piece by piece, for stones that any other node laid out. Reference and full description:
patina/tex/reference/stone_faces.py."""

from patina.core.registry import Color, FieldHandle, Float, Gray, Id, Length, Seed, TestSpec, Vec2, kernel, node
from patina.tex.nodes._spatial import BLUR_KERNELS, JFA_KERNELS, emit_blur, emit_jfa
from patina.tex.nodes.masonry import BOX
from patina.tex.reference.masonry import box_steps
from patina.tex.reference.stone_faces import CRUMB_SIZE, cells

SHAPE = ("size", "proud", "uneven", "broken", "rough", "layered", "pitted", "ragged", "worn", "cracks", "joint", "seed")

MARK = kernel("stone_mark", "pattern/stone_mark.wgsl", inputs={"pieces": Id}, outputs={"mask": Gray, "box": Color}, neighbourhood=True)
CRUMB = kernel("stone_crumb", "pattern/stone_crumb.wgsl", params=[("smallest", "f32"), ("narrowest", "f32")], inputs={"pieces": Id, "reach": Color, "near": Vec2}, outputs={"dst": Gray, "tidy": Id})
FACE = kernel("stone_faces", "pattern/stone_faces.wgsl",
              params=[(n, "u32" if n == "seed" else "f32") for n in SHAPE] + [("f", "i32"), ("f7", "i32"), ("has_bedding", "u32"), ("has_out", "u32")],
              inputs={"pieces": Id, "near": Vec2, "reach": Color, "bedding": Gray, "stand": Gray}, outputs={"dst": Color, "number": Id})
PLANE = kernel("stone_plane", "pattern/stone_plane.wgsl", inputs={"src": Color}, outputs={"dst": Gray})
OUT = kernel("stone_faces_out", "pattern/stone_faces_out.wgsl", inputs={"src": Color, "number": Id, "tight": Gray, "wide": Gray},
             outputs={"height": Gray, "id": Id, "tone": Gray, "holes": Gray, "edge": Gray, "piece": Id})


def emit_near(plan, pieces, box=True):
    """(nearest texel of an outline, reach of each piece to the left, up, right, down) of an Id field; 0 is no piece."""
    mask, a, b = plan.temp(Gray), plan.temp(Color), plan.temp(Color)
    plan.dispatch(MARK, inputs={"pieces": pieces}, outputs={"mask": mask, "box": a}, label="stone_mark")
    for step in box_steps(max(plan.ctx.size)) if box else ():
        plan.dispatch(BOX, params={"step": step}, inputs={"pieces": pieces, "src": a}, outputs={"dst": b}, label=f"stone_box_{step}")
        a, b = b, a
    return emit_jfa(plan, mask, seed_off=False, label="stone_near"), a


def stone_passes(plan):
    p, none = plan.params, FieldHandle("dummy", "none", Gray, (1, 1))
    pieces, bedding, out = plan.input("id"), plan.input("bedding"), plan.input("out")
    near, reach = emit_near(plan, pieces)
    # slivers and stray texels go to the nearest real piece
    keep, tidy = plan.temp(Gray), plan.temp(Id)
    crumb = {"smallest": CRUMB_SIZE * p["size"], "narrowest": 0.0}
    plan.dispatch(CRUMB, params=crumb, inputs={"pieces": pieces, "reach": reach, "near": near}, outputs={"dst": keep, "tidy": plan.temp(Id)}, label="stone_crumbs")
    plan.dispatch(CRUMB, params=crumb, inputs={"pieces": pieces, "reach": reach, "near": emit_jfa(plan, keep, seed_off=False, label="stone_real")},
                  outputs={"dst": plan.temp(Gray), "tidy": tidy}, label="stone_tidy")
    pieces = tidy
    near, reach = emit_near(plan, pieces)
    f, f7 = cells(p["size"], plan.ctx.size[0])
    raw, number, flat, tight, wide = plan.temp(Color), plan.temp(Id), plan.temp(Gray), plan.temp(Gray), plan.temp(Gray)
    plan.dispatch(FACE, params={**{n: p[n] for n in SHAPE}, "f": f, "f7": f7, "has_bedding": int(bedding is not None), "has_out": int(out is not None)},
                  inputs={"pieces": pieces, "near": near, "reach": reach, "bedding": bedding or none, "stand": out or none},
                  outputs={"dst": raw, "number": number}, label="stone_faces")
    plan.dispatch(PLANE, inputs={"src": raw}, outputs={"dst": flat}, label="stone_plane")
    emit_blur(plan, flat, tight, p["size"] / 88.0, "stone_tight")
    emit_blur(plan, flat, wide, p["size"] / 13.5, "stone_wide")
    plan.dispatch(OUT, inputs={"src": raw, "number": number, "tight": tight, "wide": wide}, outputs={n: plan.output(n) for n in OUT.outputs}, label="stone_out")


@node(
    "stone_faces", category="pattern", version=1,
    inputs={"id": Id}, optional_inputs={"bedding": Gray, "out": Gray},
    outputs=dict(OUT.outputs), default_output="height",
    params={
        "size": Length(0.01, 0.4, default=0.085, doc="size of the largest broken planes, fraction of the tile width: about half the height of a stone. Everything else follows from it; relief = size is true to scale"),
        "proud": Float(0.0, 1.0, default=0.5, doc="how far the stones stand out of the joints: 0 = flush, 0.5 = field stones, 1 = far out"),
        "uneven": Float(0.0, 1.0, default=0.5, doc="how much one stands out more than another and leans"),
        "broken": Float(0.0, 1.0, default=0.6, doc="depth of the large broken planes: 0 = sawn flat, 0.6 = split by hand, 1 = blasted rock"),
        "rough": Float(0.0, 1.0, default=0.5, doc="how rough it is from close up: 0 = smooth, 0.5 = sandstone, granite, 1 = lava"),
        "layered": Float(0.0, 1.0, default=0.3, doc="share of the stones that are split along beds (slate, gneiss); the others are blocky"),
        "pitted": Float(0.0, 1.0, default=0.3, doc="share of the stones with pitted, eaten faces"),
        "ragged": Float(0.0, 2.0, default=1.0, doc="how torn the outline is: 0 = as it was drawn, 1 = broken stone, 2 = very"),
        "worn": Float(0.0, 1.0, default=0.0, doc="0 = sharp edges, 0.4 = weathered, 1 = rounded by water"),
        "cracks": Float(0.0, 1.0, default=0.3, doc="hairline cracks in the faces"),
        "joint": Length(0.0, 0.1, default=0.0, doc="width taken off between pieces that touch (masonry, tiles: ids without gaps), fraction of the tile width"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    passes=stone_passes, kernels=BLUR_KERNELS + JFA_KERNELS + (MARK, BOX, CRUMB, FACE, PLANE, OUT),
    reference="patina.tex.reference.stone_faces:stone_faces",
    ranges={n: (0.0, 1.0) for n in ("tone", "holes", "edge")},
    tests=TestSpec(
        reference_tol=1e-3, reference_id_share=2e-3,
        # grain, hairline cracks and shading one texel wide at 512 against the mean of 16 texels. Measured, worst case of each: tone 0.0431, holes
        # 0.0129; the means stay the same to 0.006 and 0.001, correlation 0.95
        res_tol_outputs={"tone": 0.048, "holes": 0.015},
        skip=("roll",), skip_reason="noise and planes are anchored to the tile and to the number of the piece, so rolling the id is not meant to roll them"),
    doc="Turns flat pieces into broken stones that jut out: field stones, ashlar, slate, granite setts. Give it the id of any layout: "
        "masonry(style=\"rubble\").id, layout pieces drawn where the stones of a photo sit, hex, recess. Every piece gets a face of its own: broken planes at three "
        "sizes that meet in steps, a tilt, an outline that broke off along those planes; some stones split along beds, others blocky, some pitted. Follow "
        "it with fill_joints(s.height, id=s.id, size=the same) for the mortar. height: 0 = plane of the joints, relief = size is true to scale. id: 0 outside of the "
        "broken outline; piece: the same without the 0 (tile_random, palette(id=): each stone its own colour). tone: colour * (0.5 + s.tone), light and dark of "
        "planes, beds and grain. holes: cracks, pits, open beds (dirt). edge: 1 on the outline. bedding: 0..1, how layered here, instead of the share. out: "
        "0..1, how far each stone stands out, instead of the random (0.5 = middling). For one large rock face take broken_plates, for loose stones rocks. For fired bricks take brick_faces.",
)
def stone_faces(ctx, id, bedding, out, size, proud, uneven, broken, rough, layered, pitted, ragged, worn, cracks, joint, seed): ...
