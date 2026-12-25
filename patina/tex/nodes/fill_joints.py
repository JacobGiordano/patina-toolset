"""fill_joints: mortar between stones or bricks. Reference and full description: patina/tex/reference/fill_joints.py."""

from patina.core.registry import Color, Float, Gray, Id, Length, Seed, TestSpec, Vec2, kernel, node
from patina.tex.nodes._spatial import BLUR_KERNELS, JFA_KERNELS, emit_blur
from patina.tex.nodes.masonry import BOX
from patina.tex.nodes.stone_faces import MARK, emit_near
from patina.tex.reference.fill_joints import plan_numbers

SHAPE = ("size", "smear", "shrunk", "sandy", "cracks", "film", "sag")
FILL = kernel("fill_joints", "pattern/fill_joints.wgsl",
              params=[(n, "f32") for n in SHAPE] + [("level", "f32"), ("coarse", "f32"), ("f", "i32"), ("grains", "i32"), ("seed", "u32")],
              inputs={"stones": Gray, "pieces": Id, "near": Vec2, "soft": Gray}, outputs={"dst": Color, "more": Color})
PICK = kernel("fill_joints_pick", "pattern/fill_joints_pick.wgsl", inputs={"src": Color}, outputs={"dst": Gray})
OUT = kernel("fill_joints_out", "pattern/fill_joints_out.wgsl", inputs={"src": Color, "more": Color, "tight": Gray, "wide": Gray},
             outputs={"height": Gray, "stone": Gray, "tone": Gray, "film": Gray, "holes": Gray, "fill": Gray})


def fill_passes(plan):
    p, stones, pieces = plan.params, plan.input("height"), plan.input("id")
    near, _ = emit_near(plan, pieces, box=False)
    soft, dst, more, one, tight, wide = plan.temp(Gray), plan.temp(Color), plan.temp(Color), plan.temp(Gray), plan.temp(Gray), plan.temp(Gray)
    emit_blur(plan, stones, soft, p["size"] / 14.0, "fill_soft")
    plan.dispatch(FILL, params={**{n: p[n] for n in SHAPE}, "seed": p["seed"], **plan_numbers(p, plan.ctx.size[0])},
                  inputs={"stones": stones, "pieces": pieces, "near": near, "soft": soft}, outputs={"dst": dst, "more": more}, label="fill_joints")
    plan.dispatch(PICK, inputs={"src": dst}, outputs={"dst": one}, label="fill_pick")
    emit_blur(plan, one, tight, p["size"] / 88.0, "fill_tight")
    emit_blur(plan, one, wide, p["size"] / 13.5, "fill_wide")
    plan.dispatch(OUT, inputs={"src": dst, "more": more, "tight": tight, "wide": wide}, outputs={n: plan.output(n) for n in OUT.outputs}, label="fill_out")


@node(
    "fill_joints", category="pattern", version=1,
    inputs={"height": Gray, "id": Id},
    outputs=dict(OUT.outputs), default_output="height",
    params={
        "size": Length(0.01, 0.4, default=0.085, doc="the unit of height, fraction of the tile width: the size given to stone_faces, for other stones and bricks the relief"),
        "fill": Float(0.0, 1.0, default=0.5, doc="how full the joints are: 0.2 = raked out, 0.5 = level with the edges of the stones, 0.8 = bulging, low stones drown"),
        "smear": Float(0.0, 1.0, default=0.4, doc="how much of the edges the mortar climbs: 0 = struck clean, 0.4 = here and there, 1 = daubed over"),
        "shrunk": Float(0.0, 1.0, default=0.3, doc="stretches where it came away from the stone: a dark gap"),
        "sandy": Float(0.0, 1.0, default=0.5, doc="how much of its skin has weathered off so that the sand shows"),
        "grain": Length(0.0005, 0.02, default=0.003, doc="the coarsest sand, fraction of the tile width (4 mm on a 1.5 m tile = 0.003)"),
        "cracks": Float(0.0, 1.0, default=0.4, doc="hair cracks from drying"),
        "film": Float(0.0, 1.0, default=0.5, doc="lime left on the faces, thickest at the joints"),
        "sag": Float(0.0, 1.0, default=0.0, doc="how hollow the mortar hangs between two stones: 0 = level, 0.5 = a weathered brick joint, 1 = a deep trough"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    passes=fill_passes, kernels=BLUR_KERNELS + JFA_KERNELS + (MARK, BOX, FILL, PICK, OUT),
    reference="patina.tex.reference.fill_joints:fill_joints",
    ranges={n: (0.0, 1.0) for n in ("stone", "tone", "film", "holes")},
    tests=TestSpec(
        reference_tol=1e-3,
        # sand and cracks one texel wide at 512, and where a stone and the mortar are equally high (a flat test input). Measured, worst case of each:
        # tone 0.0417, stone 0.0237, holes 0.0031; the means stay the same to 0.002
        res_tol_outputs={"tone": 0.046, "stone": 0.027, "holes": 0.004},
        skip=("roll",), skip_reason="sand, cracks and smears are anchored to the tile, so rolling the stones is not meant to roll them"),
    doc="Mortar between stones or bricks that already have a height: stone_faces, brick_faces, or any units that stand out of a gap (id 0 = the gap). It is a rough surface of "
        "its own and whichever is higher shows, so the border is ragged as in a real wall: it climbs onto the edges here, shrank away with a dark gap there, low "
        "corners drown in it. height: both together, for the material, in the unit of the height given; size: the size of stone_faces or brick_faces (otherwise the relief of the material). stone: 1 where "
        "the stone shows: mix(lime, rock, j.stone). tone: the shade of the mortar: lime_colour * (0.5 + j.tone). film: lime left on the faces near the joints: "
        "mix(rock, lime, 0.6 * j.film). holes: cracks and pits of the mortar (dirt). fill: the surface of the mortar alone. masonry has mortar of its own; this one is for stones.",
)
def fill_joints(ctx, height, id, size, fill, smear, shrunk, sandy, grain, cracks, film, sag, seed): ...
