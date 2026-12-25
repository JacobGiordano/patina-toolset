"""broken_plates: broken plates that lie over each other. Reference and full description: patina/tex/reference/broken_plates.py."""

import math

from patina.core.registry import Color, Float, Gray, Id, Length, Seed, TestSpec, Vec2, kernel, node
from patina.tex.reference.broken_plates import sizes

SIZE = kernel(
    "broken_plates_size", "pattern/broken_plates.wgsl",
    params=[("radius", "f32"), ("thick", "f32"), ("long", "f32"), ("angle", "f32"), ("stray", "f32"), ("tilt", "f32"), ("share", "f32"), ("patchy", "f32"),
            ("ragged", "f32"), ("worn", "f32"), ("scars", "f32"), ("cells", "i32"), ("waves", "i32"), ("tries", "u32"), ("first", "u32"), ("level", "u32"), ("seed", "u32")],
    inputs={"state": Color, "ident": Id, "depth": Vec2}, outputs={"next": Color, "number": Id, "rest": Vec2}, neighbourhood=True)
LAST = kernel("broken_plates_out", "pattern/broken_plates_out.wgsl", inputs={"state": Color, "ident": Id},
              outputs={"height": Gray, "id": Id, "lip": Gray, "scar": Gray, "gap": Gray})
START = kernel("broken_plates_start", "pattern/broken_plates_start.wgsl", outputs={"next": Color, "number": Id, "rest": Vec2})


def broken_plates_passes(plan):
    p, w = plan.params, plan.ctx.size[0]
    a, b = ((plan.temp(Color), plan.temp(Id), plan.temp(Vec2)) for _ in range(2))
    plan.dispatch(START, outputs=dict(zip(START.outputs, a)), label="broken_plates_start")
    for level in sizes(p["size"] / w, p["smallest"] / w, p["stretch"], p["amount"], p["small"], w):
        plan.dispatch(SIZE, params={**level, "angle": math.radians(p["angle"]), **{n: p[n] for n in ("stray", "tilt", "patchy", "ragged", "worn", "seed")},
                                    "scars": p["scars"] if level["level"] else 0.0},
                      inputs=dict(zip(SIZE.inputs, a)), outputs=dict(zip(SIZE.outputs, b)), label="broken_plates_size")
        a, b = b, a
    plan.dispatch(LAST, inputs={"state": a[0], "ident": a[1]}, outputs={n: plan.output(n) for n in LAST.outputs}, label="broken_plates_out")


@node(
    "broken_plates", category="pattern", version=1,
    outputs={"height": Gray, "id": Id, "lip": Gray, "scar": Gray, "gap": Gray}, default_output="height",
    params={
        "size": Length(0.01, 0.35, default=0.25, doc="radius of the largest plates, fraction of the tile width"),
        "smallest": Length(0.002, 0.35, default=0.008, doc="radius of the smallest flakes; every size between the two is there. Equal to size = one size only"),
        "stretch": Float(1.0, 6.0, default=2.5, doc="how much longer the broken edge is than the plate is deep: 1 = round flakes of paint and rust, 2.5 = layered rock, 5 = bark, long ledges"),
        "angle": Float(0.0, 360.0, default=270.0, doc="the way the broken edges face, degrees: 0 = right, 90 = up, 270 = down"),
        "stray": Float(0.0, 1.0, default=0.15, doc="each its own way: 0 = all ledges in line, 0.15 = natural layers, 1 = every way (paint, rust)"),
        "tilt": Float(0.0, 1.0, default=1.0, doc="1 = plates thick at the broken edge that run out into the surface behind it (rock, bark, scales); 0 = even layers with an edge all round (paint, rust scale)"),
        "amount": Float(0.0, 1.0, default=0.7, doc="how much is covered: 1 = flake on flake, 0.2 = a few on a plain surface"),
        "small": Float(0.0, 1.0, default=0.5, doc="how many of the small ones: 0 = only the large plates, 0.5 = weathered rock, 1 = shattered down to splinters"),
        "patchy": Float(0.0, 1.0, default=0.7, doc="0 = spread evenly; 1 = much broken in some places, calm faces between them"),
        "ragged": Float(0.0, 1.0, default=0.5, doc="how torn the edges are"),
        "worn": Float(0.0, 1.0, default=0.3, doc="0 = freshly broken, 0.3 = weathered, sharp here and soft there, 1 = rounded over"),
        "scars": Float(0.0, 1.0, default=0.3, doc="share of the smaller flakes that broke out and left a hollow"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    passes=broken_plates_passes, kernels=(START, SIZE, LAST), reference="patina.tex.reference.broken_plates:broken_plates",
    ranges={n: (0.0, 1.0) for n in ("height", "lip", "scar", "gap")},
    tests=TestSpec(
        reference_tol=1e-3, reference_id_share=2e-3, reference_tie_share={n: 2e-3 for n in ("height", "lip", "scar", "gap")},      # two plates equally high
        # masks with a border a texel wide; measured, the worst case of each: lip 0.0603, scar 0.0259, gap 0.0025, their means the same to 0.024, 0.001, 0.003
        res_tol_outputs={"lip": 0.07, "scar": 0.03, "gap": 0.004},
        skip=("seam",),
        skip_reason="one long ledge along the border of the tile is no seam, but this check looks at a single line; tests/test_broken_plates.py looks at 12 seeds"),
    doc="Broken plates that lie over each other, from large to small: a layered rock face, slate, shale, bark, scaling rust, old coats of paint, "
        "plaster that comes off in sheets. Each is thick where it broke off and runs out into the surface behind it, so there are ledges "
        "with a light and a dark side and no outlines. height: relief = size / 4 for rock, size / 10 for slate, rust and paint; add a broad fbm (the face "
        "bulges) and fine_detail (the grain), both are missing here. id: one per plate, 0 = the surface under all of them (tile_random: every sheet its own shade). "
        "lip: 1 on the broken faces: paler, fresher, rougher. scar: 1 where a flake came off and left a hollow: fresh colour. gap: the dark slit under "
        "a crisp edge. Dust and silt lie on the ledges: weather, or a mask from height - blur. For stones that lie loose take rocks, for skins torn "
        "off one body peel_off.",
)
def broken_plates(ctx, size, smallest, stretch, angle, stray, tilt, amount, small, patchy, ragged, worn, scars, seed): ...
