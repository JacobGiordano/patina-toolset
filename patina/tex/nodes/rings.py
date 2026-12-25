"""rings: concentric waves around a centre, wrapped with the smooth periodic distance."""

from patina.core.registry import Enum, Float, Gray, TestSpec, Vec2Param, node
from patina.tex.reference.waves import SHAPES


@node(
    "rings", category="pattern", version=1,
    outputs={"out": Gray}, default_output="out",
    params={
        "shape": Enum(*SHAPES, default="sine",
                      doc="ring profile: sine (smooth), triangle, saw (sharp outer edge), square "
                          "(hard bands)"),
        "freq": Float(0.5, 64.0, default=8.0,
                      doc="rings per tile width near the centre (spacing 1/freq); any value tiles"),
        "center": Vec2Param(0.0, 1.0, default=(0.5, 0.5),
                            doc="centre in tile fractions, (0, 0) = top-left corner"),
        "phase": Float(0.0, 1.0, default=0.0,
                       doc="shift in cycles; increasing it moves the rings outwards"),
        "softness": Float(0.0, 0.5, default=0.0,
                          doc="edge width of saw and square in cycles (0 = one texel)"),
    },
    tileable=True, res_stable=True,
    wgsl="pattern/rings.wgsl", entry="main",
    reference="patina.tex.reference.rings:rings",
    ranges={"out": (0.0, 1.0)},
    tests=TestSpec(
        reference_tol=2e-4,  # sin()/sqrt() of the f32 distance differ by a few ulp
        # The seam check compares the border column with the whole-image mean step, so a
        # ring centre near the border, or rings at the 128 px test size's Nyquist limit,
        # read as a seam. Wrap is exact for any centre: test_patterns.py rolls the image.
        fuzz_overrides={"freq": lambda rng: float(rng.uniform(0.5, 24.0)),
                        "center": lambda rng: tuple(float(x) for x in rng.uniform(0.35, 0.65, 2))}),
    doc="Concentric rings in [0, 1] around center, freq rings per tile width. True circles out "
        "to 0.3 of the tile from the centre; beyond that they round off into squares so the "
        "pattern wraps smoothly. Use for ripples, tree rings, target patterns, hammered dents.",
)
def rings(ctx, shape, freq, center, phase, softness): ...
