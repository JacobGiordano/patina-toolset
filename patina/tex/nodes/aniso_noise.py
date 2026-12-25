"""aniso_noise: anisotropic streak noise (brushed metal, wood grain, scratches along one axis)."""

from patina.core.registry import Float, Gray, Int, IntVec2Param, Seed, TestSpec, node
from patina.tex.reference.value_noise import PHASE_SEAM_REASON


@node(
    "aniso_noise", category="noise", version=1,
    outputs={"out": Gray}, default_output="out",
    params={
        "scale": IntVec2Param(1, 1024, default=(4, 64),
                              doc="(cells along x, cells along y) per tile, whole numbers. The "
                                  "streaks run along the axis with fewer cells: (3, 200) = 3 cells "
                                  "across and 200 down = long thin horizontal lines (brushed metal), "
                                  "(2, 40) coarse horizontal wood-like bands, (200, 3) or (120, 4) = "
                                  "vertical streaks (bark, rain marks), no rotate90 needed "
                                  "(rotate90(aniso_noise(scale=(4, 120))) is vertical too)"),
        "octaves": Int(1, 6, default=2,
                       doc="layers of streaks, each twice as fine in both directions; 1 = one even "
                           "set of streaks, 2-3 add finer hairlines"),
        "gain": Float(0.0, 1.0, default=0.5,
                      doc="strength of each octave relative to the previous (0.5 typical)"),
        "seed": Seed(doc="pattern variant; two nodes with the same parameters and seed give the "
                         "identical field, so give each use its own seed (1, 2, 3...)"),
    },
    tileable=True, res_stable=True,
    wgsl="noise/aniso_noise.wgsl", entry="main",
    reference="patina.tex.reference.aniso_noise:aniso_noise",
    ranges={"out": (0.0, 1.0)},
    tests=TestSpec(skip=("seam",), skip_reason=PHASE_SEAM_REASON),
    doc="Streaky noise: scale = (cells along x, cells along y) per tile, and the streaks run along "
        "the axis with fewer cells ((3, 200) horizontal, (200, 3) vertical); every row (or column) of "
        "cells is a soft random line with its own brightness changes. Values in [0, 1] around 0.5 (mostly "
        "0.2-0.8 with the defaults); use levels for more contrast. For brushed metal roughness.",
)
def aniso_noise(ctx, scale, octaves, gain, seed): ...
