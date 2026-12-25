"""planks: rows of long boards, of one width or varied, with random, stepped or no end joints."""

from patina.core.registry import (Bool, Enum, Float, Gray, Id, IntVec2Param, Seed, TestSpec, Vec2, kernel,
                                  node)
from patina.tex.nodes.tiles import TILE_FUZZ, bevel_param, gap_param, height_var_param
from patina.tex.reference.planks import planks_ranges, stagger_step

PLANK_OUTPUTS = {"height": Gray, "id": Id, "edge": Gray, "gap": Gray, "uv": Vec2, "parity": Gray}

PLANKS_K = kernel(
    "planks_k", "pattern/planks.wgsl",
    params=[("count", "vec2<i32>"), ("length_var", "f32"), ("width_var", "f32"), ("stagger_step", "u32"),
            ("joints", "u32"), ("gap", "f32"), ("bevel", "f32"), ("height_var", "f32"), ("seed", "u32"),
            ("transpose", "u32"), ("wear", "f32")],
    outputs=PLANK_OUTPUTS)


def planks_passes(plan):
    p = plan.params
    up = p["direction"] == "y"
    plan.dispatch(PLANKS_K, params={
        "count": tuple(p["count"])[::-1] if up else tuple(p["count"]),
        "length_var": p["length_var"], "width_var": p["width_var"], "stagger_step": stagger_step(p["stagger"]),
        "joints": int(p["joints"]), "gap": p["gap"], "bevel": p["bevel"], "height_var": p["height_var"],
        "seed": p["seed"], "transpose": int(up), "wear": p["wear"]},
        outputs={n: plan.output(n) for n in PLANK_OUTPUTS}, label="planks")


# A stepped joint can land on the image border and an endless board's uv jumps there by design; the
# generic seam check reads either as a seam. tests/test_wood_weld_nodes.py checks both wraps exactly.
PLANK_TESTS = TestSpec(reference_tol=1e-5, fuzz_overrides={
    **TILE_FUZZ, "stagger": lambda rng: 0.0, "joints": lambda rng: True,
    "width_var": lambda rng: float(rng.uniform(0.0, 0.4))})


@node(
    "planks", category="pattern", version=3,
    outputs=PLANK_OUTPUTS, default_output="height",
    params={
        "count": IntVec2Param(1, 64, default=(2, 8),
                              doc="boards per row (on average) and rows per tile; (2, 8) gives "
                                  "boards about 4 times longer than wide"),
        "length_var": Float(0.0, 0.9, default=0.7,
                            doc="randomness of board ends: board lengths vary between 1 - "
                                "length_var and 1 + length_var of the average (0 = aligned ends)"),
        "gap": gap_param(0.004),
        "bevel": bevel_param(0.006),
        "height_var": height_var_param(0.25),
        "seed": Seed(),
        "direction": Enum("x", "y", default="x",
                          doc="x: horizontal rows of boards (floors, cladding); y: vertical boards (fences, "
                              "board-and-batten, doors), count=(columns across, boards per column), so "
                              "count=(13, 1) is 13 full-height boards; uv.x then runs across a board and "
                              "uv.y along it, id = 1 + board x count[0] + column"),
        "width_var": Float(0.0, 0.8, default=0.0,
                           doc="randomness of board widths: they vary between 1 - width_var and 1 + "
                               "width_var of the average and still fill the tile (0 = all the same; "
                               "0.2-0.4 = old or reclaimed timber). Borders stay straight"),
        "stagger": Float(0.0, 1.0, default=0.0,
                         doc="how far the end joints step on from one row to the next, in board lengths: "
                             "0.5 = every other row half a board (use an even row count), 0.33 = joints "
                             "climb in thirds; set length_var=0 for an exact step, or keep some for "
                             "random ends on top"),
        "joints": Bool(default=True,
                       doc="False: boards run on without end joints (cladding, long fence boards): one "
                           "board per row whatever count says along the boards, and uv along it is the "
                           "position along the tile"),
        "wear": Float(0.0, 1.0, default=0.5,
                      doc="how far the boards are from new: sides that wander, long slivers gone from the edges, frayed "
                          "ends, bevels blunt here and sharp there, faces cupped and twisted (0 = exact machined boards, "
                          "laminate; 0.2 = a well-laid floor; 0.5 = old boards; 1 = barn wood). Boards only lose wood: "
                          "id, uv and the layout stay the same"),
    },
    tileable=True, res_stable=True,
    passes=planks_passes, kernels=(PLANKS_K,),
    reference="patina.tex.reference.planks:planks",
    ranges=planks_ranges,
    tests=PLANK_TESTS,
    doc="Floorboards or wall planks: horizontal rows of boards whose ends fall at random "
        "places in each row. Outputs as tiles (height, id per board, edge, uv along the "
        "board) plus gap: a crisp mask of the open trench between boards, 1 in it and 0 on the bevel and "
        "the face (edge also ramps over the bevel). For the wood itself feed both uv and id into "
        "wood_grain(uv=b.uv, id=b.id): every board then has its own grain, cut at its edges. Boards of "
        "different widths: width_var; no end joints: joints=False; joints in steps: stagger. "
        "count=(1, N) still "
        "gives every row one end joint. Where the rows sit: "
        "like tiles with the default align=\"center\", the row borders are at y = (j + 0.5) / "
        "count[1], half a row in from the image edge (the first row straddles the top edge), so a "
        "second grid that lines up with the boards (nails, a mask per row) is tiles(count=(n, "
        "count[1])) with the default align; width_var moves each border by up to width_var / 2 of a row. "
        "Board ends fall near x = (k + 0.5) / count[0], each "
        "moved by up to length_var / 2 of a board length per row; id is 1 + row x count[0] + board. "
        "direction=\"y\" stands the boards up (fences, vertical cladding): the same layout with x and y "
        "swapped.",
)
def planks(ctx, count, length_var, gap, bevel, height_var, seed, direction, width_var, stagger, joints, wear): ...
