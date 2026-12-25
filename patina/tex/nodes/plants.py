"""plants: small plants seen from above, grown part by part. Reference and full description: patina/tex/reference/plants.py."""

from patina.core.registry import Enum, FieldHandle, Float, Gray, Id, Int, Length, Seed, TestSpec, Vec2, Vec2Param, kernel, node
from patina.tex.reference.plants import HABITS, build_table, grown

OUT = {"height": Gray, "leaf": Gray, "stem": Gray, "id": Id, "plant": Id, "uv": Vec2, "tip": Gray, "dry": Gray}
PLANTS = kernel("plants_k", "pattern/plants.wgsl",
                params=[("cells", "u32"), ("list", "u32"), ("parts", "u32"), ("has_density", "u32"), ("unit", "f32")],
                inputs={"density": Gray}, outputs=OUT, table="vec4<f32>")


def plants_passes(plan):
    p, density = plan.params, plan.input("density")
    parts, done = grown(plan.ctx, p)
    if done < int(p["count"]):
        plan.warn("W292", f"plants: only {done} of {int(p['count'])} plants were grown: together they have more than {len(parts)} leaves and stems",
                  "lower count or fullness, or raise leaf (tiny leaves on large plants are the costly case)")
    table, cells, first, start = build_table(parts, float(p["leaf"]) / plan.ctx.size[0], 1 / plan.ctx.size[0])
    plan.dispatch(PLANTS, params={"cells": cells, "list": first, "parts": start, "has_density": int(density is not None), "unit": float(p["leaf"]) / float(p["size"])},
                  inputs={"density": density or FieldHandle("dummy", "density", Gray, (1, 1))},
                  outputs={n: plan.output(n) for n in OUT}, table=table, label="plants")


@node(
    "plants", category="pattern", version=2,
    optional_inputs={"density": Gray}, outputs=OUT, default_output="height",
    params={
        "habit": Enum(*HABITS, default="grass",
                      doc="grass: tufts of thin blades, bent over by wind and neighbours, some folded; creeper: stems creeping away from a root, branching, "
                          "with pairs of small leaves (weeds between stones, ground cover); rosette: broad leaves in a circle (dandelion, plantain); "
                          "litter: dead needles, stalks and bits of leaf strewn about"),
        "count": Int(1, 20000, default=60, doc="plants per tile; with density bound fewer stay (count x its mean)"),
        "size": Length(0.005, 0.2, default=0.05, doc="how far the largest plants reach from their root, fraction of the tile width (10 cm on a 2 m tile = 0.05)"),
        "scale": Vec2Param(0.05, 1.0, default=(0.4, 1.0), doc="random size multiplier range (lo, hi) of the plants, applied to size"),
        "leaf": Length(0.0005, 0.1, default=0.004, doc="grass: width of a blade; creeper: length of a leaf; rosette, litter: width of a leaf. Fraction of the tile width"),
        "fullness": Float(0.0, 1.0, default=0.5, doc="how dense one plant is: few blades, stems and side stems, or many"),
        "upright": Float(0.0, 1.0, default=0.35, doc="0 = pressed to the ground, 1 = standing up (seen from above: shorter and higher)"),
        "dead": Float(0.0, 1.0, default=0.3, doc="share of dead blades and leaves, lowest and at the outside (output dry: colour them like straw)"),
        "leaves": Float(0.0, 1.0, default=1.0, doc="share of the leaves that are still there; creeper with 0 = bare twigs and runners"),
        "lean": Float(0.0, 1.0, default=0.0, doc="how far they all lie one way, see angle (0 = every tuft its own way, 0.5 = wind, 0.8 = hanging over a kerb or a "
                                                "bank, combed by water); not for rosette"),
        "angle": Float(0.0, 360.0, default=270.0, doc="the way they lie with lean, degrees: 0 = right, 90 = up, 270 = down"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True, passes=plants_passes, kernels=(PLANTS,), reference="patina.tex.reference.plants:plants",
    ranges={n: (0.0, 1.0) for n in ("height", "leaf", "stem", "uv", "tip", "dry")},
    # Leaves and blades are one to three texels wide at 512, and every output jumps at their outlines. The means agree at every size
    # (256 512 1024 2048: grass height .00518 .00519 .00520 .00519, leaf .0377 .0376 .0377 .0376; creeper leaf .0434 .0432 .0430
    # .0430) and the difference halves with each doubling (.0152 .0085 .0045), so only the sharpness changes, not the amount. Largest
    # height difference: .0136 at leaf = 0.1, sixty tufts of blades as wide as a hand, one over the other.
    tests=TestSpec(reference_tol=4e-3, res_limits={"count": 250},      # 5000 = a lawn, blade on blade: nothing of it is a texel wide at 512; uv and tip jump from blade to blade
                   res_tol_outputs={"height": 0.015, "leaf": 0.06, "stem": 0.02, "uv": 0.065, "tip": 0.06, "dry": 0.05}, skip=("roll",), skip_reason="the plants are anchored to the tile, so rolling density is not meant to roll them"),
    doc="Grass, weeds, ground cover and creepers, seen from above: each plant is grown leaf by leaf, no two alike, with real overlaps. "
        "Put them where they belong with density (in the gaps between stones: 1 - cavity(...); along a kerb; on soil), read at each "
        "root. height: how the leaves lie, pressed flat "
        "(a height map has no air under a blade, so at full height each would be a wall): at most three times leaf, in units of size, so "
        "lay it on with size / relief of the material. leaf, stem: masks of the two, soft at the edges. dry: 1 = dead, 0 = green, tips in between. id: one per leaf, blade or piece of "
        "stem (tile_random for its green); plant: one per plant (some dry, some fresh). uv.x: along the leaf, uv.y: across it, 0.5 = "
        "the midrib. tip: 0 at the root, 1 at the ends of the plant (reddish or dry at the root, pale young tips). Lay them over the "
        "ground as a layer with height = ground.blur + a little of plants.height, so they follow it.",
)
def plants(ctx, density, habit, count, size, scale, leaf, fullness, upright, dead, leaves, lean, angle, seed): ...
