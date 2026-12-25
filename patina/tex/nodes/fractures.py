"""fractures: crack networks (mud, plaster, glaze) or one or a few long fractures (concrete,
tiles, stone), with branching secondary cracks, a V-groove depth and the distance to the
nearest crack. Reference and full description: patina/tex/reference/fractures.py."""

from patina.core.registry import Enum, Float, Gray, Id, Int, Length, Seed, TestSpec, Vec2, node
from patina.tex.reference.fractures import MODES, line_table


@node(
    "fractures", category="pattern", version=4,
    optional_inputs={"mask": Gray},
    outputs={"depth": Gray, "dist": Gray, "id": Id, "crack_id": Id, "uv": Vec2},
    default_output="depth",
    params={
        "mode": Enum(*MODES, default="network",
                     doc="network: a mesh of main fractures around plates (mud, plaster, glaze); "
                         "lines: count long fractures that run across the whole tile (a cracked "
                         "slab or tile; mask them to the tiles you want)"),
        "scale": Int(1, 32, default=5,
                     doc="network: plates per tile edge (whole number, so it tiles); about "
                         "scale x scale plates"),
        "count": Int(1, 8, default=2,
                     doc="lines: number of long fractures; each crosses the whole tile and "
                         "wraps, so it shows as 1 to 3 parallel passes (see angle)"),
        "angle": Float(-180.0, 180.0, default=0.0,
                       doc="lines: main direction of the fractures in degrees (0 = along x, 90 = "
                           "along y, +y down); snapped to the nearest direction that tiles: 0 or "
                           "90 (one pass across the tile), 45 or -45 (two diagonal passes), "
                           "26.6, -26.6, 63.4 or -63.4 (three passes); `patina stats` lists the "
                           "direction each fracture got"),
        "angle_spread": Float(0.0, 180.0, default=90.0,
                              doc="lines: random direction range around angle (before the snap; "
                                  "under about 20 every fracture snaps to the same direction)"),
        "strands": Int(1, 3, default=3,
                       doc="lines: most passes one fracture may show per tile: 1 = only 0 and "
                           "90 degrees, 2 = also 45 and -45, 3 = also 26.6 and 63.4 (the angle "
                           "snaps to the nearest allowed direction)"),
        "width": Length(0.0005, 0.05, default=0.004,
                        doc="width of the main cracks, fraction of the tile width (0.002 = "
                            "hairline, 0.01 = open gap); narrower than 2 texels draws a 2 texel "
                            "line of lower depth, so the average stays the same at "
                            "every size: the peak is then about (width in texels) / 2 (0.0016 "
                            "at 512 px is 0.8 texels and peaks near 0.4), so a threshold above "
                            "that removes the cracks; threshold under the peak, or keep width "
                            "at 2 / size or more (W210 and patina stats name it)"),
        "width_var": Float(0.0, 1.0, default=0.5,
                           doc="how much the width changes along a crack (0 = even width; 1 = "
                               "pinches to nothing in places)"),
        "wiggle": Float(0.0, 1.0, default=0.5,
                        doc="how much the cracks wander (0 = straight polygon edges or straight "
                            "lines)"),
        "branches": Float(0.0, 1.0, default=0.5,
                          doc="how much of the area gets finer secondary cracks that split the "
                              "plates (0 = none, 1 = nearly everywhere); they come in patches "
                              "and thin out to nothing at a patch's border"),
        "detail": Int(2, 64, default=16,
                      doc="cells per tile edge of the secondary cracks (whole number); larger = "
                          "smaller pieces"),
        "branch_width": Float(0.0, 1.0, default=0.5,
                              doc="width of the secondary cracks relative to width"),
        "reach": Length(0.0, 0.5, default=0.08,
                        doc="lines: how far the secondary cracks reach out from the long "
                            "fractures, fraction of the tile width (they fade out)"),
        "seed": Seed(),
        "rough": Float(0.0, 1.0, default=0.5,
                       doc="how broken the cracks are: crooked down to the pixel, opening and closing, each with its own "
                           "width, the two walls different, lips crumbled out here and there (0 = clean even grooves along "
                           "smooth lines, for glass, glaze or cut joints; 0.25 = crisp; 1 = crumbling asphalt)"),
    },
    tileable=True, res_stable=True,
    wgsl="pattern/fractures.wgsl", entry="main",
    table=line_table, table_type="vec4<f32>",
    reference="patina.tex.reference.fractures:fractures",
    ranges={"depth": (0.0, 1.0), "dist": (0.0, 0.5), "uv": (-1.5, 1.5)},
    tests=TestSpec(
        reference_tol=2e-3,  # sin/cos noise sums, central differences over 1/2048 and the V groove
        # (1 / half width texels per unit of distance) magnify float rounding to about 1e-3
        # 32 plates per tile at 512 px are 16 texels wide with 2-texel cracks: where main and
        # secondary V grooves meet, max() of point samples differs from the box average by
        # about 0.01 (measured 0.0101); a sampling limit of max-combined lines, not units.
        # Broken walls (rough 0.5) add to it: 0.0051 at scale 5, 0.0114 at 16, 0.0151 at 24 (rough 0: 0.0034, 0.0067,
        # 0.0089), always 13 % of the output's mean deviation, while the means agree to 2 % (0.0536 vs 0.0546 at 16).
        res_limits={"scale": 12, "detail": 32},   # detail 64: 8-texel cells at 512 px, same effect
        # Thin grooves cover a few % of the tile, so the output's mean deviation is small (0.02-0.03)
        # and the point-sample vs box-average difference of 1-2 texel lines (0.003-0.0037,
        # measured) is 12-15 % of it. The means agree to 1 % at every width (no unit error:
        # 0.0229 vs 0.0230 at the defaults, 0.1097 vs 0.1097 at width 0.02).
        res_rel_tol=0.2,
        # uv jumps by about a plate width where one plate meets the next (like an id): the box
        # average of a jump is not a resolution effect (0.0145 measured at scale 24, where plates
        # are 21 texels wide at 512).
        res_tol_outputs={"uv": 0.03},
        # id and crack_id pick the nearer of two float distances (two fractures, two Voronoi
        # cells). On a near-tie (distances equal to about 1e-5) GPU and numpy can pick differently:
        # 8 of 4.9 M texels over 300 fuzzed lines cases on an RTX GPU, each a tie
        # (tests/test_fractures.py::test_crack_id_flips_are_near_ties). Never more than 0.1 %.
        reference_id_share=0.001,
        skip=("roll",),
        skip_reason="crack positions are anchored to the tile, so rolling the mask is not meant "
                    "to roll the cracks; the mask is read per texel (tests/test_fractures.py)"),
    doc="Cracks: a network of fractures around plates (mode network) or count long fractures "
        "across the tile (mode lines), each with finer secondary cracks that branch off and end "
        "at random corners. depth: a groove with broken walls (rough), 1 at the centre of a main crack (secondary "
        "cracks 0.7), 0 elsewhere; subtract it from height and use it as a dark mask. dist: "
        "distance to the nearest crack centre line in tile widths (0..0.5), for plates that "
        "curl up or dirt that collects along cracks (the mask does not change it). id: one per "
        "plate (network; 1 everywhere in lines mode), for tile_random: per-plate tone, height, "
        "curl. uv: position inside the plate from its centre point, in plate widths (about "
        "-0.7..0.7; lines mode 0): a per-plate tilt is uv.x * a + uv.y * b with a, b from "
        "tile_random(id). crack_id: one per crack segment, the crack nearest to the texel (a "
        "network edge between two plates, a quarter-tile piece of a long fracture, or a "
        "secondary crack edge): tile_random(crack_id).value.threshold(0.6) picks segments, for "
        "sealed cracks or weeds in some of them. Optional "
        "mask (Gray 0..1, read per texel): depth is multiplied by it, so cracks stop at its "
        "edge (inside chosen tiles: tiles(...).edge and tile_random(...id) thresholded).",
)
def fractures(ctx, mask, mode, scale, count, angle, angle_spread, strands, width, width_var,
              wiggle, branches, detail, branch_width, reach, seed, rough): ...
