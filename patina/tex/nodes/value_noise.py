"""value_noise: periodic lattice value noise (smooth or linear)."""

from patina.core.registry import Enum, Gray, Int, Seed, TestSpec, node
from patina.tex.reference.value_noise import PHASE_SEAM_REASON


@node(
    "value_noise", category="noise", version=2,
    outputs={"out": Gray}, default_output="out",
    params={
        "freq": Int(1, 512, default=8,
                    doc="lattice cells per tile (whole number, so it tiles); 2-8 for big soft blotches, "
                        "32-128 for fine mottling"),
        "interp": Enum("smooth", "linear", "quintic", default="smooth",
                       doc="smooth: soft round blobs, no flat spots (cubic B-spline, a little lower "
                           "contrast); linear: faceted, with creases along the grid; quintic: flat "
                           "plateaus at the grid points, square-ish blocks"),
        "seed": Seed(doc="pattern variant; two nodes with the same parameters and seed give the "
                         "identical field, so give each use its own seed (1, 2, 3...)"),
    },
    tileable=True, res_stable=True,
    wgsl="noise/value_noise.wgsl", entry="main",
    reference="patina.tex.reference.value_noise:value_noise",
    ranges={"out": (0.0, 1.0)},
    # freq above 128 is under 4 texels per cell at 512 px (cf. perlin)
    tests=TestSpec(skip=("seam",), skip_reason=PHASE_SEAM_REASON, res_limits={"freq": 128}),
    doc="Soft blotchy noise: random gray values on a grid of freq x freq cells, blended between "
        "grid points. Values in [0, 1], mean about 0.5; blockier and less even than perlin.",
)
def value_noise(ctx, freq, interp, seed): ...
