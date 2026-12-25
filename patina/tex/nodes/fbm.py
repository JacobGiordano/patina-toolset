"""fbm: fractal sum of perlin, value or worley octaves (fbm, ridged, billow, turbulence)."""

from patina.core.registry import Enum, Float, Gray, Int, Seed, TestSpec, node


@node(
    "fbm", category="noise", version=2,
    outputs={"out": Gray}, default_output="out",
    params={
        "basis": Enum("perlin", "value", "worley", default="perlin",
                      doc="noise summed per octave: perlin = smooth organic, value = blotchier, "
                          "worley = cellular pits and bumps"),
        "freq": Int(1, 256, default=2,
                    doc="size of the first (largest) octave; whole number. perlin and value use a "
                        "tilted grid with about 2.2 x freq cells across the tile (worley: freq cells). "
                        "1-2 for big cloudy shapes, 4-8 for medium grunge, 60-200 for grain: finer "
                        "than about 4 texels per cell flickers at small render sizes"),
        "octaves": Int(1, 10, default=5,
                       doc="number of layers, each with twice the frequency of the last; 4-6 is "
                           "typical. Octaves finer than about 4 texels per cell fade out at low "
                           "render sizes (they would only alias)"),
        "gain": Float(0.0, 1.0, default=0.5,
                      doc="amplitude of each octave relative to the previous: 0.3-0.4 smooth, "
                          "0.5 natural, 0.6-0.8 rough and grainy"),
        "mode": Enum("fbm", "ridged", "billow", "turbulence", default="fbm",
                     doc="fbm: soft clouds around 0.5; ridged: bright sharp crests on dark (mountain "
                         "ridges, veins, cracks); billow: puffy rounded lumps with thin dark creases; "
                         "turbulence: dark with sharp creases and soft bright patches (smoke, marble)"),
        "seed": Seed(doc="pattern variant; two nodes with the same parameters and seed give the "
                         "identical field, so give each use its own seed (1, 2, 3...)"),
    },
    tileable=True, res_stable=True,
    wgsl="noise/fbm.wgsl", entry="main",
    reference="patina.tex.reference.fbm:fbm",
    ranges={"out": (0.0, 1.0)},
    # freq 64 on the tilted grid is about 143 cells (3.6 texels per cell at 512, octave 1 at
    # 1.8): finer than a 512 point sample can match against a box-filtered 2048 render.
    tests=TestSpec(res_limits={"freq": 32}),
    doc="Fractal noise: octaves of the basis noise, each twice as fine and gain times weaker, in "
        "[0, 1]. perlin and value octaves sit on grids tilted about 27 degrees (alternating), so "
        "no straight lines or blocky shapes along the tile edges. Contrast is low (5-95% of values: "
        "fbm 0.35-0.65, ridged 0.15-0.85, billow 0.2-0.7, turbulence 0.1-0.4); follow it with "
        "levels or auto_levels to use the full range.",
)
def fbm(ctx, basis, freq, octaves, gain, mode, seed): ...
