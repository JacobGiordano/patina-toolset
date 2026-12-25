"""weld_seam: a weld bead along one seam or along every panel border. Reference and full description:
patina/tex/reference/weld_seam.py."""

from patina.core.registry import (Enum, Float, Gray, IntVec2Param, Length, Seed, TestSpec, Vec2Param, node)
from patina.tex.reference.weld_seam import ALIGNS, seam_table


@node(
    "weld_seam", category="pattern", version=2,
    outputs={"height": Gray, "bead": Gray, "toe": Gray, "halo": Gray}, default_output="height",
    params={
        "start": Vec2Param(-1.0, 2.0, default=(0.0, 0.5),
                           doc="where the seam starts, tile coordinates (x right, y down)"),
        "end": Vec2Param(-1.0, 2.0, default=(1.0, 0.5),
                         doc="where it ends. A whole tile away from start ((0, 0.5) to (1, 0.5), or "
                             "(0.3, 0) to (0.3, 1)) it runs on without ends and tiles; any other seam "
                             "has a round start and an end crater. The same point twice: a tack weld"),
        "panels": IntVec2Param(0, 32, default=(0, 0),
                               doc="(nx, ny): weld every border of tiles(count=(nx, ny)) instead: nx "
                                   "seams down and ny across, start and end unused. (2, 0) = two seams "
                                   "down the tile only; (0, 0) = the single seam"),
        "align": Enum(*ALIGNS, default="center",
                      doc="where the panel borders sit, as in tiles(align=...): center (half a panel in "
                          "from the image edge) or edge (on it)"),
        "width": Length(0.004, 0.1, default=0.03,
                        doc="width of the bead, fraction of the tile width (8 mm on a 1 m tile = 0.008)"),
        "width_var": Float(0.0, 1.0, default=0.25,
                           doc="how uneven the bead's width is (0 = machine weld, 0.3 = by hand, 0.7 = a "
                               "rough repair)"),
        "ripple_spacing": Length(0.001, 0.05, default=0.007,
                                 doc="distance between ripples, fraction of the tile width; about a fifth "
                                     "to a third of the width. Under 4 texels they fade out"),
        "ripple_depth": Float(0.0, 1.0, default=0.5,
                              doc="how deep the creases between ripples are (0.2 = smooth MIG, 0.5 = "
                                  "TIG, 0.8 = coarse stick weld)"),
        "wander": Length(0.0, 0.02, default=0.0015,
                         doc="how far the bead drifts off the straight line, fraction of the tile width "
                             "(slow drift; keep it under a fifth of the width)"),
        "undercut": Float(0.0, 1.0, default=0.6,
                          doc="depth of the groove burnt into the plate along both edges of the bead"),
        "halo_width": Length(0.0, 0.1, default=0.02,
                             doc="how far heat tint, soot or rust reaches beside the bead, fraction of "
                                 "the tile width; half to one bead width looks right (0 = none)"),
        "rough": Float(0.0, 1.0, default=0.5,
                       doc="how much of a hand is in it: uneven ripples that lean and vary in depth, ragged toes, lumps, "
                           "a scale on the metal, craters and lumps where the welder stopped and went on (0 = an exactly "
                           "regular bead, 0.2 = robot or TIG, 0.5 = by hand, 1 = a rough repair)"),
        "spatter": Float(0.0, 1.0, default=0.25,
                         doc="drops of metal stuck to the plate within about two widths of the bead; they are part of "
                             "height and bead (0 = none, as for TIG; 0.25 = MIG; 0.7 = dirty stick weld)"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    wgsl="pattern/weld_seam.wgsl", entry="main",
    table=seam_table, table_type="vec4<f32>",
    reference="patina.tex.reference.weld_seam:weld_seam",
    ranges={"height": (0.0, 1.0), "bead": (0.0, 1.0), "toe": (0.0, 1.0), "halo": (0.0, 1.0)},
    tests=TestSpec(
        # positions along a seam up to 4 tiles long, divided by a ripple a texel or two long
        reference_tol=1e-3,
        skip=("seam",),
        skip_reason="a ripple's crease always lies near the start of the seam, on the image border: its step is larger "
                    "than the mean step the check compares with (never larger than at the other creases); "
                    "tests/test_wood_weld_nodes.py::test_welds_wrap checks the wrap against the largest step",
        # a bead on or beside the image border (align="edge", a free start and end) reads as a seam to
        # the generic check; tests/test_wood_weld_nodes.py checks the wrap by shifting the seam
        fuzz_overrides={"align": lambda rng: "center",
                        "start": lambda rng: (0.0, 0.5), "end": lambda rng: (1.0, 0.5),
                        "panels": lambda rng: tuple(int(v) for v in rng.integers(0, 4, 2))}),
    doc="A weld: a raised bead of overlapping ripples (each frozen puddle over the edge of the last), a "
        "groove burnt into the plate along both edges, and a thin ragged halo of heat tint or rust beside "
        "it. One seam from start to end, or panels=(nx, ny) for every border of tiles(count=(nx, ny)). "
        "No two ripples are alike (rough). height: the plate is flat at 0.25, the bead rises to 1, the grooves go below 0.25; add it to a "
        "plate as plate + (w.height - 0.25) * 0.4. bead: mask of the weld metal (bare, metallic), drops of spatter included. toe: mask "
        "of the grooves, for dark dirt. halo: mask beside the bead only, 0 on it: use it for the rust or "
        "soot layer instead of a blurred seam, which gives a wide smear. A weld is straight: do not warp it.",
)
def weld_seam(ctx, start, end, panels, align, width, width_var, ripple_spacing, ripple_depth, wander, undercut,
              halo_width, rough, spatter, seed): ...
