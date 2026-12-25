"""white_noise: one uniform random value per grid cell (nearest lookup)."""

from patina.core.registry import Gray, Int, Seed, TestSpec, node


@node(
    "white_noise", category="noise", version=1,
    outputs={"out": Gray}, default_output="out",
    params={
        "cells": Int(1, 4096, default=256,
                     doc="grid cells per tile edge (whole number); each cell gets one random value. "
                         "Set it to the render size for per-pixel grain; smaller values give square "
                         "blocks that keep their size at any resolution"),
        "seed": Seed(doc="pattern variant; two nodes with the same parameters and seed give the "
                         "identical field, so give each use its own seed (1, 2, 3...)"),
    },
    tileable=True, res_stable=True,
    wgsl="noise/white_noise.wgsl", entry="main",
    reference="patina.tex.reference.white_noise:white_noise",
    ranges={"out": (0.0, 1.0)},
    # more cells than texels cannot be shown at 512 px: each texel point-samples one cell
    tests=TestSpec(res_limits={"cells": 512}),
    doc="Uncorrelated random gray value per cell of a cells x cells grid (hard-edged, no smoothing), "
        "uniform in [0, 1). Use for grain, dithering, sparkle masks (threshold it) or per-cell jitter. "
        "Cells wider than about 2 texels show as hard square blocks: for speckle use cells = the render "
        "size, or blur it by about half a cell (W274 reports cells 2 to 16 texels wide read without a blur).",
)
def white_noise(ctx, cells, seed): ...
