"""worley: periodic cellular (Voronoi) noise with f1, f2 and a per-cell id."""

from patina.core.registry import Enum, Float, Gray, Int, Seed, TestSpec, node
from patina.tex.reference.worley import worley_range


@node(
    "worley", category="noise", version=4,
    outputs={"f1": Gray, "f2": Gray, "id": Gray, "edge": Gray, "border": Gray}, default_output="f1",
    params={
        "scale": Int(1, 1024, default=8,
                     doc="cells per tile edge (whole number, so it tiles); about scale x scale cells "
                         "in total. 4-16 for stones or cells, 32-64 for fine pores, 128-1024 for grit "
                         "(cells under about 2 texels turn into noise)"),
        "jitter": Float(0.0, 1.0, default=1.0,
                        doc="how far points stray from the cell centres: 0 = regular square grid, "
                            "1 = fully random, organic cells"),
        "metric": Enum("euclid", "manhattan", "chebyshev", default="euclid",
                       doc="distance shape: euclid gives round cells, manhattan diamond-ish facets, "
                           "chebyshev square-ish blocks"),
        "seed": Seed(doc="pattern variant; two nodes with the same parameters and seed give the "
                         "identical field, so give each use its own seed (1, 2, 3...)"),
        "stretch": Int(1, 16, default=1,
                       doc="cells this many times longer along `along` (1 = round cells; 3-6 for "
                           "bark plates, wood checks, elongated stones): scale cells across, "
                           "scale / stretch (rounded, at least 1) along, so it still tiles: pick a scale the "
                           "stretch divides, with 3 or more cells along (`check` warns, W277)"),
        "along": Enum("y", "x", default="y",
                      doc="the axis the cells are stretched along (y = down the image: bark; x = "
                          "across: planks)"),
        "bend": Float(0.0, 1.0, default=0.0,
                      doc="how crooked the cell borders are (0 = the exact straight polygons; 0.3 = broken stone, "
                          "chippings; 0.6 = mud plates, bark, flaking paint; 1 = lumps). Bent at the size of a cell and "
                          "at every size below, so no warp() is needed after it; ids and distances follow"),
    },
    tileable=True, res_stable=True,
    wgsl="noise/worley.wgsl", entry="main",
    reference="patina.tex.reference.worley:worley",
    ranges=worley_range,
    # Above about 32 cells the hard edges dominate the 512-vs-2048 difference: id jumps at every
    # cell border (a 512 texel on a border point-samples one id, the 2048 box mixes two; 0.019 at
    # scale 64) and the f1 cone tips and ridges are sharp (0.013 at scale 128). Limit 0.01.
    tests=TestSpec(
        res_limits={"scale": 32},
        # stretch and along are not fuzzed here (the draws would also shift every other fuzzed
        # case): with few cells along one axis and sub-texel cells along the other at 64-128 px,
        # the seam heuristic reads ordinary cell borders as seams. tests/test_worley_stretch.py
        # checks stretched cells against the reference, their seams at 512 and their ranges.
        fuzz_overrides={"stretch": lambda rng: 1, "along": lambda rng: "y"}),
    doc="Cellular (Voronoi) noise on scale x scale jittered cells. f1 = distance to the nearest cell "
        "point (0 at each point, about 0.5-1 at cell borders: dark dots in bright cells); f2 = distance "
        "to the second nearest (mostly 0.4-1.2); edge = f2 - f1 (0 exactly on the cell borders, "
        "brighter inside: threshold it for cracks and grout lines, invert it for raised cells); id = "
        "one random gray in [0, 1) per cell (flat patches, for per-stone colour, input to "
        "tile_random); border = straight-line distance to the cell's own polygon outline (0 on "
        "the outline, up to about 0.7 at the middle of big cells): unlike edge its width does not depend "
        "on the neighbouring cell, so border.smoothstep(0, 0.08) gives crisp angular stones or chippings "
        "with an even gap. Distances are about cell widths, scaled per metric so f1 and edge stay "
        "within [0, 1] in 99.9% of texels for every metric. Units: a distance d of f1, f2, edge or "
        "border is d / scale of the tile width, while blur sigma, radius and width parameters are "
        "tile widths: border.smoothstep(0, 0.06) at scale 6 is a gap of about 0.06 / 6 = 0.01 of the "
        "tile, and a blur(0.014) after it closes that gap; blur by at most a third of the gap. "
        "stretch makes long cells (bark plates, checks, long stones): scale cells across and "
        "scale / stretch along `along`; f1, f2 and edge then stretch with the cells, while "
        "border stays a true distance in widths across, so its gaps are even on every side. The borders are "
        "ruled straight unless bend is set: use it for anything that grew, cracked or broke.",
)
def worley(ctx, scale, jitter, metric, seed, stretch, along, bend): ...
