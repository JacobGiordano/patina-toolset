"""crack_line: one crack between two chosen points, or one crack in each of a chosen number of grid
cells. Reference and full description: patina/tex/reference/crack_line.py."""

from patina.core.registry import (Enum, Float, Gray, Id, Int, IntVec2Param, Length, Seed, TestSpec,
                                  Vec2Param, node)
from patina.tex.reference.crack_line import ALIGNS, crack_table


@node(
    "crack_line", category="pattern", version=3,
    outputs={"depth": Gray, "dist": Gray, "along": Gray, "id": Id}, default_output="depth",
    params={
        "start": Vec2Param(-1.0, 2.0, default=(0.1, 0.25),
                           doc="where the crack starts: tile coordinates (0..1, x right, y down) with "
                               "count (1, 1), else coordinates inside each cell; outside 0..1 starts "
                               "it past the edge"),
        "end": Vec2Param(-1.0, 2.0, default=(0.9, 0.7),
                         doc="where the crack ends, like start"),
        "count": IntVec2Param(1, 16, default=(1, 1),
                              doc="cells across and down: (1, 1) = one crack in the tile, drawn so it "
                                  "tiles (it continues over the tile edge); (4, 4) = the cells of "
                                  "tiles(count=(4, 4)), each crack cut at its cell's border"),
        "align": Enum(*ALIGNS, default="center",
                      doc="where the cell borders sit, as in tiles(align=...): center (tiles' "
                          "default) or edge (borders on the image edge); not used with count (1, 1)"),
        "chance": Float(0.0, 1.0, default=1.0,
                        doc="share of the cells that get a crack: exactly round(chance x cells) "
                            "of them (at least one), so 0.25 of 16 tiles is 4 cracked tiles"),
        "jitter": Float(0.0, 1.0, default=0.3,
                        doc="how far each cell's crack ends move from start and end, up to 0.3 of "
                            "the cell at 1 (0 = all cracks alike)"),
        "width": Length(0.0005, 0.05, default=0.004,
                        doc="width of the crack at its widest, fraction of the tile width; under 2 "
                            "texels it is drawn 2 texels wide and fainter"),
        "width_var": Float(0.0, 1.0, default=0.5,
                           doc="how much the width changes along the crack (0 = even)"),
        "taper": Float(0.0, 1.0, default=0.8,
                       doc="how much the crack narrows at both ends (1 = to a point)"),
        "wiggle": Float(0.0, 1.0, default=0.5,
                        doc="how much the crack wanders sideways (0 = a straight line; 1 = about "
                            "a tenth of its length)"),
        "branches": Int(0, 12, default=2,
                        doc="side cracks per crack, leaving it at 25-60 degrees"),
        "branch_length": Length(0.0, 0.5, default=0.08,
                                doc="longest side crack, fraction of the tile width"),
        "jagged": Float(0.0, 1.0, default=0.0,
                        doc="angular brittle kinks (0 = smooth wandering curve; 1 = sharp "
                            "piecewise-linear fracture kinks around stones/aggregate)"),
        "spall": Float(0.0, 1.0, default=0.0,
                       doc="asymmetric chipped/spalled edge breakup along the crack walls "
                           "(0 = clean V-groove; 0.5-0.9 = chipped asphalt/concrete lip)"),
        "sub_branches": Int(0, 4, default=0,
                            doc="secondary micro-forks sprouting off each primary branch"),
        "seed": Seed(),
        "rough": Float(0.0, 1.0, default=0.5,
                       doc="how broken the crack is: crooked down to the pixel, opening and closing, the two walls different, "
                           "lips crumbled out here and there (0 = a clean even groove, for glass or a cut; 0.25 = crisp; "
                           "1 = crumbling asphalt)"),
    },
    tileable=True, res_stable=True,
    wgsl="pattern/crack_line.wgsl", entry="main",
    table=crack_table, table_type="vec4<f32>",
    reference="patina.tex.reference.crack_line:crack_line",
    ranges={"depth": (0.0, 1.0), "dist": (0.0, 0.5), "along": (0.0, 1.0)},
    tests=TestSpec(
        reference_tol=2e-3,  # distances to 96+ segments in f32; the V groove multiplies them by texels
        # along is the crack's own value (not faded like depth) on the texels a thin crack covers:
        # a 2-texel line at 512 covers more of the tile than the 2048 line box-averaged (0.0011 mean
        # at the defaults, where along itself averages 0.004)
        res_tol_outputs={"along": 0.005},
        # align="edge" puts cell borders (where every crack is cut and dist and id jump) on the
        # image border, which the generic seam check reads as a seam; tests/test_crack.py checks it
        fuzz_overrides={"align": lambda rng: "center"},
        # The crack is anchored to the tile (like fractures), so rolling has nothing to roll.
        skip=("roll",),
        skip_reason="the crack is placed in tile coordinates; nothing is read from an input"),
    doc="One crack between two chosen points (a crack across a wall or a slab, not a network and "
        "not a line that wraps round the tile), or, with count, one crack in each of exactly "
        "round(chance x cells) grid cells that line up with tiles(count=..., align=...) (cracked "
        "floor tiles: a predictable number, each cut at its tile's border). The crack wanders "
        "(wiggle), changes width (width_var), narrows to its ends (taper) and sends side cracks "
        "(branches, branch_length). depth: a groove with broken walls (rough), 1 at the centre of the crack (lower where it "
        "is narrow), 0 elsewhere; subtract it from height and use it as a dark mask. dist: distance "
        "to the crack's centre line in tile widths (0..0.5) in cells that have a crack, 0.5 "
        "elsewhere (dirt along the crack: 1 - dist.smoothstep(0, 0.01)). along: 0 at start to 1 at "
        "end on the crack itself, 0 off it (a side crack has the value where it leaves). id: 1 + the cell's index in cells "
        "with a crack (the whole cell), 0 elsewhere. With count (1, 1) the crack tiles: a part "
        "past the tile edge shows on the other side, as on the next tile of a wall (a strip, "
        "material(tile=\"x\"), wraps it across only).",
)
def crack_line(ctx, start, end, count, align, chance, jitter, width, width_var, taper, wiggle, branches,
          branch_length, jagged, spall, sub_branches, seed, rough): ...
