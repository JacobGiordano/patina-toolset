"""warp: domain warp of a Gray or Color field by built-in noise, a Vec2 field or a height's slope."""

from patina.core.registry import Gray, GrayOrColor, Int, Length, Like, Seed, TestSpec, Vec2, node

_ROLL_REASON = (
    "the built-in warp noise is anchored to the tile, so shifting x alone is not meant to shift the "
    "output the same way; tests/test_noise_nodes.py checks roll invariance with `by` and `by_slope` "
    "bound (rolled together with x) and the seam of the built-in path")


@node(
    "warp", category="filter", version=1,
    inputs={"x": GrayOrColor},
    optional_inputs={"by": Vec2, "by_slope": Gray},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "amount": Length(0.0, 0.5, default=0.03,
                         doc="largest displacement, as a fraction of the tile width: 0.01-0.03 "
                             "wobbly edges, 0.05-0.1 swirled and smeared, above 0.2 unrecognisable"),
        "freq": Int(1, 64, default=4,
                    doc="built-in noise only: cells per tile of its largest wobble (whole number); "
                        "2-4 broad bends, 16+ fine jitter"),
        "octaves": Int(1, 6, default=2,
                       doc="built-in noise only: layers of finer wobble (each twice the frequency, "
                           "half the strength)"),
        "seed": Seed(doc="pattern variant; two nodes with the same parameters and seed give the "
                         "identical field, so give each use its own seed (1, 2, 3...)"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    wgsl="filter/warp.wgsl", entry="main",
    reference="patina.tex.reference.warp:warp",
    ranges={"out": (0.0, 1.0)},
    # reference_tol: displacements reach 0.5 tile (64 texels at 128 px); the f32 error of the
    # noise (cos/sin, ~1e-7 relative) times that distance moves the sample point by ~1e-5 texel,
    # and the harness's uniform-noise inputs change by up to 1 per texel.
    tests=TestSpec(skip=("roll",), skip_reason=_ROLL_REASON, reference_tol=5e-5,
                   # freq 64 with octave 1 at 128 cells (4 texels at 512) under a 15-texel
                   # displacement is chaotic: a 512 point sample cannot match 2048 box-filtered.
                   res_limits={"freq": 32}),
    doc="Domain warp: pushes the pixels of x (Gray or Color) around by up to amount (fraction of "
        "the tile), wrapping at the borders. With nothing bound it uses its own smooth noise (freq, octaves, seed: give each warp "
        "its own seed or two warps move the same way). Bind by (Vec2, components in -1..1, scaled by "
        "amount) to move pixels by a vector field, or by_slope (Gray height) to slide x downhill on "
        "that height by amount. Output stays within x's value range.",
)
def warp(ctx, x, by, by_slope, amount, freq, octaves, seed): ...
