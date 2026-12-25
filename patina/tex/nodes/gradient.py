"""gradient: tileable linear ramp or radial falloff."""

from patina.core.registry import Enum, Float, Gray, IntVec2Param, Length, TestSpec, Vec2Param, node


@node(
    "gradient", category="shape", version=1,
    outputs={"out": Gray}, default_output="out",
    params={
        "mode": Enum("linear", "radial", default="linear",
                     doc="linear: tileable ramp up and back down; radial: 1 at center falling to "
                         "0 at radius"),
        "freq": IntVec2Param(-16, 16, default=(1, 0),
                             doc="linear only: ramps (kx, ky) across and down the tile; (1, 0) = "
                                 "one rise and fall left to right"),
        "phase": Float(0.0, 1.0, default=0.0,
                       doc="linear only: shift in cycles; positive phase moves the ramp back along freq "
                           "(left for (k, 0), up for (0, k)); phase=0.25 puts the peak (1) on the tile "
                           "border"),
        "center": Vec2Param(0.0, 1.0, default=(0.5, 0.5),
                            doc="radial only: centre in tile fractions"),
        "radius": Length(0.01, 0.55, default=0.3,
                         doc="radial only: where the falloff reaches 0, fraction of the tile width"),
    },
    tileable=True, res_stable=True,
    wgsl="shape/gradient.wgsl", entry="main",
    reference="patina.tex.reference.gradient:gradient",
    ranges={"out": (0.0, 1.0)},
    tests=TestSpec(
        # A radial falloff touching the border column reads as a seam to the seam check
        # (border column vs whole-image mean step); wrap is exact for any centre and radius
        # (test_patterns.py rolls the image), so fuzzing keeps the spot off the border.
        fuzz_overrides={"center": lambda rng: tuple(float(x) for x in rng.uniform(0.35, 0.65, 2)),
                        "radius": lambda rng: float(rng.uniform(0.01, 0.25))}),
    doc="Tileable gradients in [0, 1]. linear: a triangle ramp along freq=(kx, ky), 0.5 at the "
        "tile border, 1 a quarter cycle in, 0 at three quarters (a plain 0-to-1 ramp cannot "
        "tile); with t = kx * x + ky * y + phase (y down), the value is 1 at t = 1/4 and 0 at t = 3/4. radial: linear falloff from center to radius, circular out to 0.3 of the tile, "
        "rounded-square beyond, so it wraps smoothly.",
)
def gradient(ctx, mode, freq, phase, center, radius): ...
