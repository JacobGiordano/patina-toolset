"""smear: one-sided smear along a fixed direction, with a fading tail."""

from patina.core.registry import Enum, Float, Gray, GrayOrColor, Length, Like, TestSpec, node


@node(
    "smear", category="filter", version=1,
    inputs={"x": GrayOrColor},
    optional_inputs={"length_by": Gray},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "angle": Float(-180.0, 180.0, default=0.0,
                       doc="direction the tails point, degrees (0 = along +x, to the right; "
                           "90 = along +y, down the image), as in scratches"),
        "length": Length(0.0, 0.5, default=0.05,
                         doc="tail length, fraction of the tile width"),
        "falloff": Float(0.0, 4.0, default=1.0,
                         doc="how the tail fades: weight (1 - s)^falloff from the mark (s = 0) "
                             "to the tail's end (s = 1); 0 = no fade, a hard end"),
        "mode": Enum("max", "average", default="max",
                     doc="max: marks stay as they are and gain a fading tail (dragged dirt, "
                         "rain streaks); average: a one-sided motion blur"),
        "length_at": Enum("tail", "mark", default="mark",
                          doc="where length_by is read: mark = at the mark the tail comes from, so "
                              "each run has its own length and still fades to 0 at its end (runs of "
                              "different lengths); tail = where the tail lands, so tails stop where "
                              "length_by is low (confines tails to an area; they end cut off there)"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    wgsl="filter/smear.wgsl", entry="main",
    reference="patina.tex.reference.smear:smear",
    ranges={"out": (0.0, 1.0)},
    # reference_tol: offsets reach 0.5 tile (64 texels at 128 px); the f32 error of cos/sin
    # (~1e-7 relative) moves a sample by ~1e-5 texel on inputs that change by up to 1 per texel.
    tests=TestSpec(reference_tol=5e-5,
                   # length 0.5 at 2048 is 256 steps of 4 texels: max over a 16-32 cycle input
                   # then depends on where the steps land. Real use (0.02-0.1) is stable.
                   res_limits={"length": 0.1}),
    doc="Smears x (Gray or Color) one way along a fixed angle: every bright mark keeps its "
        "shape and gains a tail of up to length (fraction of the tile) pointing along angle, "
        "fading by falloff (max mode), or x is motion-blurred one way (average). Optional "
        "length_by (Gray 0..1) scales the length: by default it is read at the mark, so every "
        "run gets its own length and fades to 0 at its end (length_by = a noise or the marks' "
        "own random value); length_at=\"tail\" reads it where the tail lands instead (tails stop "
        "where it is low, cut off flat). Use for dragged dirt and motion (angle 90 runs down the "
        "image); every mark keeps its own width all the way down and starts blunt, so thin rain "
        "and rust runs that taper and are narrower than their source are trickle. A blur after "
        "smear lowers the peak of thin tails (a 2-texel tail blurred by 4 texels keeps about a "
        "third): read it with patina stats before levels. length is at most 0.5 of the tile; longer runs: "
        "smear the result again (smear(smear(x, angle=90, length=0.5, falloff=0), angle=90, "
        "length=0.3)). Runs with crisp, fingered ends and a tide line are seep. Unlike "
        "directional_blur it is one-sided; unlike slope_blur the direction is the same everywhere.",
)
def smear(ctx, x, length_by, angle, length, falloff, mode, length_at): ...
