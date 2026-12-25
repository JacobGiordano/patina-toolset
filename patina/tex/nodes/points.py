"""points: scatter's stamps at positions the recipe lists (holes in a row, a polished spot, tie holes).

passes() turns the list into scatter's bucket table on the host and runs scatter's stamp kernel
(pattern/scatter.wgsl), so every shape, profile and output works as in scatter.
"""

from patina.core.registry import (Enum, FieldHandle, Float, Gray, Id, IntVec2Param, Length, Positions, Seed,
                                  TestSpec, Vec2, Vec2Param, node)
from patina.tex.nodes.scatter import SCATTER_K
from patina.tex.reference import rng
from patina.tex.reference.points import point_stamps, points_ranges
from patina.tex.reference.scatter import (COMBINES, OUTLINES, PROFILES, STAMP_SHAPES, build_table, natural_reach,
                                            natural_strength)


def _dummy(name):
    return FieldHandle("dummy", name, Gray, (1, 1))


def points_passes(plan):
    p = plan.params
    st = point_stamps(plan.ctx, p)
    k = natural_strength(p)
    grid, table = build_table(plan.ctx, p["shape"], p["softness"], st, k)
    plan.dispatch(SCATTER_K, params={
        "shape": STAMP_SHAPES.index(p["shape"]), "profile": PROFILES.index(p["profile"]),
        "combine": COMBINES.index(p["combine"]), "softness": float(p["softness"]), "grid": grid,
        "stamp_grid": 1, "seed_hash": int(rng.hash_seed(plan.ctx.seed, p["seed"])),
        "has_stamp": 0, "has_density": 0, "has_value_from": 0,
        "natural": k, "reach": natural_reach(p["shape"], k)},
        inputs={"stamp": _dummy("stamp"), "density": _dummy("density"), "value_from": _dummy("value_from")},
        outputs={"height": plan.output("height"), "id": plan.output("id"), "uv": plan.output("uv")},
        table=table, label=plan.decl.name)


def _dense_positions(rng_):
    # a few sparse spots would leave most of a check's picture empty: fuzzing spreads many small ones
    n = int(rng_.integers(150, 256))
    return tuple((float(x), float(y)) for x, y in rng_.uniform(0.0, 1.0, (n, 2)))


@node(
    "points", category="pattern", version=2,
    outputs={"height": Gray, "id": Id, "uv": Vec2}, default_output="height",
    params={
        "positions": Positions(default=((0.5, 0.5),), min_len=1, max_len=256,
                               doc="where the marks go: a list of (x, y) in tile fractions, (0, 0) the "
                                   "top-left corner, (1, 1) the bottom-right, +y down, e.g. "
                                   "[(0.25, 0.45), (0.75, 0.45)]; 1 to 256 positions, any order"),
        "shape": Enum(*STAMP_SHAPES, default="disc",
                      doc="the mark: disc, square, line (a bar, see aspect), star, leaf, pebble, chip, "
                          "footprint, tuft, as in scatter"),
        "size": Length(0.001, 0.2, default=0.02,
                       doc="mark radius (half the bar length for line), fraction of the tile width"),
        "scale": Vec2Param(0.0, 1.0, default=(1.0, 1.0),
                           doc="random size multiplier range (lo, hi) per mark; (1, 1) = all exactly size"),
        "aspect": Float(0.02, 1.0, default=0.15, doc="line, leaf and tuft: width over length"),
        "angle": Float(-180.0, 180.0, default=0.0, doc="rotation in degrees"),
        "angle_spread": Float(0.0, 360.0, default=0.0,
                              doc="random rotation range in degrees around angle (0 = all the same)"),
        "value": Vec2Param(0.0, 1.0, default=(1.0, 1.0),
                           doc="random height range (lo, hi) per mark; (1, 1) = all 1"),
        "profile": Enum(*PROFILES, default="flat",
                        doc="cross-section: flat (a plateau: masks, holes), dome (rounded), cone (pointed); "
                            "noise added before a threshold only breaks up a cone or dome outline (a flat "
                            "mark is 1 inside, only its soft rim moves)"),
        "softness": Float(0.0, 1.0, default=0.1,
                          doc="edge ramp as a fraction of the mark's inner radius (0 = one texel, "
                              "anti-aliased)"),
        "jitter": Length(0.0, 0.1, default=0.0,
                         doc="random shift of each mark, up to this far on each axis, fraction of the "
                             "tile width (0 = exactly at the positions; hand-set holes are never "
                             "perfectly in line)"),
        "combine": Enum(*COMBINES, default="max",
                        doc="max: overlapping marks keep the highest; add: they pile up"),
        "seed": Seed(),
        "repeat": IntVec2Param(1, 64, default=(1, 1),
                               doc="(nx, ny): draw the list in every cell of an nx x ny grid that starts at "
                                   "the image's top-left corner (as tiles(align=\"edge\")); positions are "
                                   "then spots inside one cell, (0.5, 0.1) = centred, near the cell's top. "
                                   "Nails at fixed rows on every board: positions=[(0.5, 0.15), (0.5, "
                                   "0.85)], repeat=(13, 1). (1, 1) = positions in the whole tile; at most "
                                   "8192 marks in all"),
        "outline": Enum(*OUTLINES, default="auto",
                        doc="as in scatter. natural: every mark bent, broken and grained in its own way; clean: the "
                            "exact shape; auto: clean for disc, square and star (drilled holes, rivets), natural for "
                            "the others"),
        "rough": Float(0.0, 1.0, default=0.5,
                       doc="natural marks: how far they depart from the clean shape (0 = clean, 0.5 = ordinary, "
                           "1 = ragged)"),
    },
    tileable=True, res_stable=True,
    passes=points_passes, kernels=(SCATTER_K,),
    reference="patina.tex.reference.points:points",
    ranges=points_ranges,
    tests=TestSpec(
        skip=("seam",),
        skip_reason="the generic check compares the border column's mean step with the rest of the picture, for ids of at most "
                    "256 marks a coin toss (23.1 against a limit of 22.4 where the wrap is exact); "
                    "tests/test_scatter_shapes.py::test_points_wrap compares a list shifted by half a tile, every texel",
        reference_tol=1e-4,  # scatter's kernel: atan2/sqrt of f32 offsets
        res_tol_outputs={"uv": 0.03},   # as scatter: uv jumps where two marks meet
        fuzz_overrides={"positions": _dense_positions,
                        "repeat": lambda rng_: (int(rng_.integers(1, 3)), int(rng_.integers(1, 3))),
                        "size": lambda rng_: float(rng_.uniform(0.005, 0.03))}),
    doc="Draws a mark at each position in a list: holes in a row, tie holes in formwork, rivets "
        "on a seam, one polished spot, where rust runs or water stains start. Same shapes, "
        "profiles and outputs as scatter, at chosen spots instead of random ones. height: the "
        "marks (0 between them; with the flat profile a mask); id: 1 + the index of the mark in "
        "the list (0 where none), so tile_random(p.id) or a mark's own value picks some of them; "
        "uv: position inside the mark, (0, 0) at its centre, about -1..1 over its size. A mark "
        "across the tile border wraps to the other side, so the result tiles. Runs from the "
        "marks: seep(p.height, angle=90) (fingers with crisp ends) or smear(p.height, angle=90) "
        "(a soft fade).",
)
def points(ctx, positions, shape, size, scale, aspect, angle, angle_spread, value, profile, softness,
           jitter, combine, seed, repeat, outline, rough): ...
