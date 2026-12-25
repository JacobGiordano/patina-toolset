"""ashlar: stone blocks in courses of different heights (coursed ashlar and rubble, rock-faced block)."""

from patina.core.registry import Float, IntVec2Param, Seed, TestSpec, node
from patina.tex.nodes.tiles import (TILE_OUTPUTS, bevel_param, corner_param, gap_param, height_var_param,
                                    size_var_param, wear_param)
from patina.tex.reference.ashlar import course_table
from patina.tex.reference.tiles import tiles_ranges


@node(
    "ashlar", category="pattern", version=3,
    outputs=TILE_OUTPUTS, default_output="height",
    params={
        "count": IntVec2Param(1, 64, default=(4, 6),
                              doc="blocks per course (on average) and courses per tile (whole numbers, so "
                                  "it wraps)"),
        "course_var": Float(0.0, 0.8, default=0.5,
                            doc="how much the course heights differ: each course is 1 - course_var to 1 + "
                                "course_var of the average (0 = all equal, as bricks)"),
        "length_var": Float(0.0, 0.9, default=0.5,
                            doc="how much the block lengths differ in a course: 1 - length_var to 1 + "
                                "length_var of the average (0 = equal blocks, joints in line every other "
                                "course)"),
        "row_offset": Float(-0.5, 0.5, default=0.5,
                            doc="shift of every other course in block lengths (0.5 = joints over the "
                                "middle of the block below, before length_var moves them)"),
        "gap": gap_param(0.006),
        "bevel": bevel_param(0.008),
        "height_var": height_var_param(0.1),
        "size_var": size_var_param(),
        "corner": corner_param(),
        "wear": wear_param(0.5, "0.2 = freshly dressed stone, 0.5 = an old wall, 1 = a ruin"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    wgsl="pattern/ashlar.wgsl", entry="main",
    table=lambda ctx, params: course_table(ctx, params), table_type="f32",
    reference="patina.tex.reference.ashlar:ashlar",
    ranges=tiles_ranges,
    # gaps sit on the top edge (the first course starts there), which the generic seam heuristic reads
    # as a seam: the fuzz keeps gaps and bevels narrow; exact wrap is tested in tests/test_ashlar.py
    tests=TestSpec(reference_tol=1e-5, skip=("seam",),
                   skip_reason="the first course starts on the image's top edge, so a joint runs along it; "
                               "tests/test_ashlar.py checks the exact wrap",
                   fuzz_overrides={"count": lambda rng: tuple(int(x) for x in rng.integers(1, 9, 2)),
                                   "gap": lambda rng: float(rng.uniform(0.0, 0.02)),
                                   "bevel": lambda rng: float(rng.uniform(0.0, 0.02)),
                                   "size_var": lambda rng: float(rng.uniform(0.0, 0.2))}),
    doc="Stone blocks in courses of different heights, the blocks of each course of different lengths: "
        "coursed ashlar, squared rubble, rock-faced concrete block, a bridge or castle wall. Same "
        "outputs as tiles (height, id = 1 + course x count[0] + block, edge, uv inside the block, parity), "
        "so tile_random(a.id), a.pick(...) and a.uv work as on bricks. Courses start at the image's top "
        "edge (course 0 is the top one); the tile wraps. course_var = 0 and length_var = 0 is a brick "
        "bond. Rubble: add size_var (uneven joints) and corner. Rock-faced fronts: a wide bevel and a "
        "pitched face (see the cookbook \"ashlar wall\").",
)
def ashlar(ctx, count, course_var, length_var, row_offset, gap, bevel, height_var, size_var, corner, wear, seed): ...
