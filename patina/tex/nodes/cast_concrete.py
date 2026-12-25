"""cast_concrete: concrete as it comes out of the form. Reference and full description: patina/tex/reference/cast_concrete.py."""

from patina.core.registry import FieldHandle, Float, Gray, Int, IntVec2Param, Length, Positions, Seed, TestSpec, kernel, node
from patina.tex.reference.cast_concrete import ties_at

SHAPE = ("size", "holes", "patchy", "tie_size", "joint_at", "crumbled", "sandy", "rough", "uneven", "cloudy")
CAST = kernel("cast_concrete", "pattern/cast_concrete.wgsl",
              params=[(n, "f32") for n in SHAPE] + [("joints", "i32"), ("seed", "u32"), ("has_density", "u32"), ("has_broken", "u32")],
              inputs={"density": Gray, "broken": Gray}, outputs={n: Gray for n in ("height", "tone", "holes", "ties", "drips", "sand")}, table="vec4<f32>")


def cast_passes(plan):
    p, none = plan.params, FieldHandle("dummy", "none", Gray, (1, 1))
    density, broken = plan.input("density"), plan.input("broken")
    plan.dispatch(CAST, params={**{n: p[n] for n in SHAPE}, "joints": p["joints"], "seed": p["seed"], "has_density": int(density is not None), "has_broken": int(broken is not None)},
                  inputs={"density": density or none, "broken": broken or none}, outputs={n: plan.output(n) for n in CAST.outputs}, table=ties_at(p), label="cast_concrete")


@node(
    "cast_concrete", category="pattern", version=1,
    optional_inputs={"density": Gray, "broken": Gray},
    outputs=dict(CAST.outputs), default_output="height",
    params={
        "size": Length(0.001, 0.1, default=0.0075, doc="the largest blow holes across, fraction of the tile width (3 cm on a 4 m wall = 0.0075); relief = size is true to scale"),
        "holes": Float(0.0, 1.0, default=0.5, doc="blow holes: 0 = none, 0.3 = good work, 0.5 = ordinary, 1 = badly shaken"),
        "patchy": Float(0.0, 1.0, default=0.5, doc="how much they gather in swarms"),
        "tie_size": Length(0.0, 0.1, default=0.015, doc="tie holes across, fraction of the tile width (6 cm on a 4 m wall = 0.015); 0 = none"),
        "ties": Positions(default=((0.5, 0.5),), min_len=1, max_len=64, doc="where they are: a list of (x, y), (0, 0) the top-left corner, +y down; with repeat, inside one cell"),
        "repeat": IntVec2Param(1, 8, default=(3, 3), doc="(nx, ny): the list in every cell of an nx x ny grid"),
        "joints": Int(0, 8, default=1, doc="joints between two pours, level lines across the wall; 0 = none"),
        "joint_at": Float(0.0, 1.0, default=0.35, doc="height of the first one, 0 = top; the others follow evenly"),
        "crumbled": Float(0.0, 1.0, default=0.4, doc="how much of the joints has broken out"),
        "sandy": Float(0.0, 1.0, default=0.4, doc="how much of the smooth skin has weathered off so that the sand shows"),
        "rough": Float(0.0, 1.0, default=0.5, doc="grain of the surface: 0 = steel form, 0.5 = plywood, 1 = weathered"),
        "uneven": Float(0.0, 1.0, default=0.5, doc="slow bulges of the form"),
        "cloudy": Float(0.0, 1.0, default=0.4, doc="light and dark clouds in some places, drying marks; the rest stays calm"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    passes=cast_passes, kernels=(CAST,),
    reference="patina.tex.reference.cast_concrete:cast_concrete",
    ranges={n: (0.0, 1.0) for n in ("tone", "holes", "ties", "drips", "sand")},
    tests=TestSpec(
        reference_tol=2e-3,
        # grain and sand one texel wide at 512; measured, the worst case of each: tone 0.0145, sand 0.0350, height 0.0103 (deep holes), means the same to
        # 0.002. holes 0.0046, mean lower by up to 0.0025 at 512: blow holes smaller than a texel are left out there (patchy 1: thousands of them)
        res_tol_outputs={"tone": 0.017, "sand": 0.039, "height": 0.013, "holes": 0.006},
        skip=("roll", "seam"), skip_reason="holes, joints and grain are anchored to the tile, density and broken only steer them; one level joint and rows of holes "
                                           "read as a seam to a check of single lines, tests/test_concrete.py compares the border with every other line"),
    doc="Concrete as it comes out of the form, cut into the relief: few and uneven blow holes in swarms, round tie holes with a chipped rim, level joints between two pours "
        "that open and crumble in places, patches where the skin has weathered off, and a skin that stays calm over most of the wall. height: relief = size is true to scale. "
        "tone: colour * (0.5 + c.tone). holes: 0..1, dirt in blow holes, joints and tie holes: mix(grey, dark, c.holes * 0.9). ties: the tie holes alone (plug them, rust). "
        "drips: where water seeps out: water_stains(source=c.drips, length=0.08, width=0.02). sand: where the skin is gone (rougher, warmer). density: where the blow holes "
        "are, 0.5 = as usual. broken: where the joints have broken out, 0..1, instead of crumbled. Rain from the top edge: water_stains(surface=c.tone). For cracks add "
        "crack_line or fractures, for board marks planks.",
)
def cast_concrete(ctx, density, broken, size, holes, patchy, tie_size, ties, repeat, joints, joint_at, crumbled, sandy, rough, uneven, cloudy, seed): ...
