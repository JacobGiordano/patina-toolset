"""tiles: rectangular tile grid with gap, rounded bevel, per-tile height and ids.

TILES_K (pattern/tiles.wgsl) is shared with hex; each node is a
single dispatch through passes() with its own defaults and layout.
"""

from patina.core.registry import (Enum, Float, Gray, Id, IntVec2Param, Length, RegistryError, Seed, TestSpec,
                                  Vec2, kernel, node)
from patina.tex.reference.tiles import LAYOUTS, tiles_ranges

TILES_K = kernel(
    "tiles_k", "pattern/tiles.wgsl",
    params=[("arrangement", "u32"), ("count", "vec2<i32>"), ("row_offset", "f32"), ("gap", "f32"),
            ("bevel", "f32"), ("height_var", "f32"), ("seed", "u32"),
            ("origin", "f32"), ("row_jitter", "f32"), ("size_var", "f32"), ("corner", "f32"),
            ("transpose", "u32"), ("wear", "f32")],
    outputs={"height": Gray, "id": Id, "edge": Gray, "uv": Vec2, "parity": Gray})

TILE_OUTPUTS = {"height": Gray, "id": Id, "edge": Gray, "uv": Vec2, "parity": Gray}


def dispatch_tiles(plan, layout, row_offset=0.0, origin=0.5, transpose=False):
    p = plan.params
    count = tuple(p["count"])[::-1] if transpose else tuple(p["count"])
    plan.dispatch(TILES_K, params={
        "arrangement": LAYOUTS.index(layout), "count": count, "row_offset": row_offset,
        "gap": p["gap"], "bevel": p["bevel"], "height_var": p["height_var"],
        "seed": p["seed"], "origin": origin,
        "row_jitter": p.get("row_jitter", 0.0), "size_var": p.get("size_var", 0.0),
        "corner": p.get("corner", 0.0), "transpose": int(transpose), "wear": p["wear"]},
        outputs={n: plan.output(n) for n in TILE_OUTPUTS}, label=plan.decl.name)


def tiles_passes(plan):
    p = plan.params
    co = float(p.get("column_offset", 0.0))
    if co != 0.0 and float(p["row_offset"]) != 0.0:
        raise RegistryError("tiles: row_offset and column_offset cannot both be set (a grid staggers "
                            "one way); keep one at 0")
    # a column stagger is the row layout with x and y swapped (pattern/tiles.wgsl params.transpose)
    dispatch_tiles(plan, "rect", row_offset=co if co != 0.0 else p["row_offset"],
                   origin=ALIGN_ORIGIN[p.get("align", "center")], transpose=co != 0.0)


# tiles(align=...): where the cell borders sit (origin = cell fraction between the image edge and
# the first border; the rect layout only)
ALIGN_ORIGIN = {"center": 0.5, "edge": 0.0}


# Shared parameter docs (each node needs its own Param objects).
def gap_param(default):
    return Length(0.0, 0.05, default=default,
                  doc="grout/mortar gap between tiles, fraction of the tile width (0.005 = thin "
                      "line, 0.02 = wide mortar)")


def bevel_param(default):
    return Length(0.0, 0.1, default=default,
                  doc="width of the rounded edge from the gap up to the tile top, fraction of the "
                      "tile width (0 = sharp, anti-aliased); capped at what fits")


def align_param():
    return Enum("center", "edge", default="center",
                doc="where the cell borders sit. center: half a cell in from the image edge (borders at "
                    "x = (i + 0.5) / count[0] and y = (j + 0.5) / count[1]; id 1 has its top-left corner "
                    "at x = 0.5 / count[0], y = -0.5 / count[1], so it straddles the top edge). edge: on "
                    "the image edge (borders at x = i / count[0], y = j / count[1]; uv (0, 0) is the "
                    "image's top-left corner, id 1 the top-left cell). row_offset r then shifts even "
                    "rows (0, 2, ..., counted from the top) by -r/2 and odd rows by +r/2 cells. Both tile. "
                    "One cell as a mask: t.cell(column, row)")


def row_jitter_param():
    return Float(0.0, 1.0, default=0.0,
                 doc="random extra shift of each row, up to +-row_jitter/2 cells on top of row_offset "
                     "(0 = straight courses; 0.3-0.6 = setts or rubble laid in rough rows). Separate "
                     "from align, which only moves where the grid starts")


def size_var_param():
    return Float(0.0, 0.5, default=0.0,
                 doc="random size per tile: each side moves in by its own random share of size_var x "
                     "half a cell, so faces get smaller and sit off-centre and the joints vary in width "
                     "(0 = all faces fill their cell; 0.2-0.4 = hand-cut stones). id and uv still "
                     "cover the whole cell")


def corner_param():
    return Length(0.0, 0.1, default=0.0,
                  doc="radius of rounded tile-face corners, fraction of the tile width (0 = square; "
                      "about a quarter of the cell = worn setts); capped at what fits")


def height_var_param(default):
    return Float(0.0, 1.0, default=default,
                 doc="random per-tile height drop: each tile top is 1 - height_var x random "
                     "(0 = all tops at 1)")


def wear_param(default, hint):
    return Float(0.0, 1.0, default=default,
                 doc="how worn the pieces are: edges that run in and out down to the texel, bites and knocked corners, "
                     "bevels blunt here and crisp there, faces that tilt and swell, no two alike (0 = exact, cut by a "
                     f"machine; {hint}). Pieces only lose material: id, uv and the layout stay the same")


# Bevel and gap must stay clear of the tile border nearest the image border (a quarter cell
# with row offsets, see reference/tiles.py) or the seam check reads them as a seam; fuzzing
# keeps counts moderate and bevels narrow. Exact wrap: tests/test_patterns.py.
TILE_FUZZ = {
    "count": lambda rng: tuple(int(x) for x in rng.integers(1, 9, 2)),
    "gap": lambda rng: float(rng.uniform(0.0, 0.02)),
    "bevel": lambda rng: float(rng.uniform(0.0, 0.02)),
    # align="edge" puts gaps on the image border, which the generic seam heuristic reads as a seam;
    # its exact wrap (a shift of the default layout) is tested in tests/test_a5_r3_tiling.py
    "align": lambda rng: "center",
    # row_jitter can put a column border on the image border (read as a seam): its exact wrap is
    # tested in tests/test_tiles_rows.py; size_var kept small so gaps stay off the image border
    "row_jitter": lambda rng: 0.0,
    "size_var": lambda rng: float(rng.uniform(0.0, 0.2)),
}
TILE_TESTS = TestSpec(reference_tol=1e-5, fuzz_overrides=TILE_FUZZ)
# column_offset with a row_offset is refused (E205); the column stagger is tested in tests/test_tiles_rows.py
RECT_TESTS = TestSpec(reference_tol=1e-5, fuzz_overrides={**TILE_FUZZ, "column_offset": lambda rng: 0.0})


@node(
    "tiles", category="pattern", version=4,
    outputs=TILE_OUTPUTS, default_output="height",
    params={
        "count": IntVec2Param(1, 64, default=(4, 4),
                              doc="tiles across and down the tile (integers, so it wraps)"),
        "row_offset": Float(-0.5, 0.5, default=0.0,
                            doc="shift of every other row in tile widths (0.5 = half-bond); use "
                                "an even row count for a clean stagger"),
        "column_offset": Float(-0.5, 0.5, default=0.0,
                               doc="shift of every other column down, in tile heights (0.5 = "
                                   "joints halfway between the neighbours': standing-seam sheets, "
                                   "vertical boards, stacked pans); use an even column count. "
                                   "Not together with row_offset. row_jitter then shifts columns"),
        "gap": gap_param(0.005),
        "bevel": bevel_param(0.01),
        "height_var": height_var_param(0.0),
        "align": align_param(),
        "seed": Seed(),
        "row_jitter": row_jitter_param(),
        "size_var": size_var_param(),
        "corner": corner_param(),
        "wear": wear_param(0.0, "0.2 = old wall tiles, 0.5 = worn pavers and flagstones, 1 = crumbling"),
    },
    tileable=True, res_stable=True,
    passes=tiles_passes, kernels=(TILES_K,),
    reference="patina.tex.reference.tiles:tiles",
    ranges=tiles_ranges,
    tests=RECT_TESTS,
    doc="Grid of rectangular tiles. height: 0 in the gap, rounded bevel up to the tile top (1, "
        "or lower with height_var). id: 1 + row x count[0] + column, the same over a whole tile "
        "(gap texels carry their tile's id). edge: 1 in the gap fading to 0 across the bevel. "
        "uv: position inside the tile, (0, 0) top-left to (1, 1). parity: 0 or 1, alternating "
        "like a chessboard ((column + row) mod 2; use even counts so it also alternates across "
        "the tile border): alternate colours, orientations or finishes per tile. Where cells sit: by "
        "default (align=\"center\") the borders are half a cell in from the image edge, at x = (i + 0.5) / "
        "count[0] and y = (j + 0.5) / count[1]; so with count=(2, 1) uv (0, 0) is at image (0.25, 0.5) and "
        "uv.y runs 0 to 1 from the middle of the image down, across the bottom edge, back to the middle. "
        "align=\"edge\" puts the borders on the image edge (uv (0, 0) = the image's top-left corner): "
        "tiles(count=(1, 1), gap=0, bevel=0, align=\"edge\").uv.y is a plain ramp, 0 at the top to 1 at the "
        "bottom (with a jump at the edge where the tile repeats). With the default alignment count=(1, N) "
        "still draws one end joint per row (the tile meets its own wrapped copy mid-tile). For rows "
        "without end joints: t = tiles(count=(1, N)); "
        "max(t.height, t.height.offset(shift=(0.5, 0))) and min(t.edge, t.edge.offset(shift=(0.5, 0))) "
        "(t.id is already one id per row). Rough work (setts, rubble, old pavers): row_jitter shifts "
        "each row by its own random amount, size_var shrinks and moves each face inside its cell "
        "(uneven joints), corner rounds the face corners, wear breaks the ruled edges; all 0 by default. column_offset staggers "
        "columns instead of rows (the same layout with x and y swapped: id still 1 + row x count[0] + "
        "column, uv still (across, down)).",
)
def tiles(ctx, count, row_offset, column_offset, gap, bevel, height_var, align, seed, row_jitter, size_var,
          corner, wear): ...
