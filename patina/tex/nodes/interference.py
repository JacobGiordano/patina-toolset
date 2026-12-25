"""interference: sum of N seeded radial or straight waves."""

from patina.core.registry import Enum, Float, Gray, Int, Seed, TestSpec, node


@node(
    "interference", category="pattern", version=1,
    outputs={"out": Gray}, default_output="out",
    params={
        "mode": Enum("radial", "planar", default="radial",
                     doc="radial: ring waves from random points (water drops); planar: straight "
                         "waves in random directions (caustic-like moire)"),
        "sources": Int(1, 16, default=4, doc="number of wave sources; 3-6 look natural"),
        "freq": Float(1.0, 64.0, default=12.0,
                      doc="waves per tile width; planar rounds each wave to an integer vector"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    wgsl="pattern/interference.wgsl", entry="main",
    reference="patina.tex.reference.interference:interference",
    ranges={"out": (0.0, 1.0)},
    tests=TestSpec(reference_tol=2e-4),  # sums of cos() of f32 phases; a few ulp per term
    doc="Interference of several seeded waves, 0.5 + 0.5 x mean of cosines, in [0, 1]. "
        "Radial sources give overlapping ripples; planar gives moire and caustic-like bands.",
)
def interference(ctx, mode, sources, freq, seed): ...
