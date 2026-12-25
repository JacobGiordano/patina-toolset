"""perlin: periodic gradient noise (exemplar generator, see docs/CONTRIBUTING-NODES.md)."""

from patina.core.registry import Gray, Int, Seed, TestSpec, node


@node(
    "perlin", category="noise", version=2,
    outputs={"out": Gray}, default_output="out",
    params={
        "freq": Int(1, 256, default=8, doc="lattice cells per tile; an integer, so the noise wraps"),
        "seed": Seed(doc="pattern variant; two nodes with the same parameters and seed give the "
                         "identical field, so give each use its own seed (1, 2, 3...)"),
    },
    tileable=True, res_stable=True,
    wgsl="noise/perlin.wgsl", entry="main",
    reference="patina.tex.reference.perlin:perlin",
    ranges={"out": (0.0, 1.0)},
    # freq 256 is 2 texels per cell at 512 px: a point sample there cannot match a 2048 render.
    tests=TestSpec(res_limits={"freq": 128}),
    doc="Smooth periodic gradient (Perlin) noise around 0.5, in [0, 1]; freq cells across the tile.",
)
def perlin(ctx, freq, seed): ...
