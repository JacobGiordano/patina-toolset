"""waves: straight periodic waves (sine, triangle, saw, square) along an integer wave vector.

Single dispatch through passes() so the host can snap angle + cycles to an
integer vector and compute the anti-alias edge width once for GPU and numpy.
"""

import math

from patina.core.registry import Enum, Float, Gray, Int, IntVec2Param, TestSpec, kernel, node
from patina.tex.reference.waves import SHAPES, edge_width, waves_vector, waves_warnings

WAVES_K = kernel(
    "waves_k", "pattern/waves.wgsl",
    params=[("shape", "u32"), ("k", "vec2<i32>"), ("phase", "f32"), ("edge", "f32")],
    outputs={"out": Gray})


def waves_passes(plan):
    p = plan.params
    kx, ky = waves_vector(p)
    fp = math.sqrt(float(kx * kx + ky * ky)) / plan.ctx.size[0]
    plan.dispatch(WAVES_K, params={
        "shape": SHAPES.index(p["shape"]), "k": (kx, ky), "phase": p["phase"],
        "edge": float(edge_width(p["softness"], fp))},
        outputs={"out": plan.output("out")}, label="waves")
    for w in waves_warnings(p):
        plan.warn(w["code"], w["message"], w.get("hint"))


@node(
    "waves", category="pattern", version=1,
    outputs={"out": Gray}, default_output="out",
    params={
        "shape": Enum(*SHAPES, default="sine",
                      doc="sine (smooth), triangle (straight ramps), saw (ramp then drop), "
                          "square (hard 50% stripes)"),
        "freq": IntVec2Param(-64, 64, default=(8, 0),
                             doc="integer wave vector (kx, ky): kx cycles across the tile, ky down "
                                 "it; (8, 0) = 8 vertical stripes, (0, 8) = 8 horizontal, (4, 4) = "
                                 "diagonal; integers, so it tiles"),
        "phase": Float(0.0, 1.0, default=0.0,
                       doc="shift in cycles (0.5 = half a wave); positive phase moves the waves back "
                           "along freq (left for (k, 0), up for (0, k)); at 0 no edge sits on the tile "
                           "border; phase=0.125 puts a sine or triangle peak on the tile border"),
        "angle": Float(-180.0, 180.0, default=0.0,
                       doc="direction in degrees, used only when cycles > 0: 0 = waves travel "
                           "along x (vertical stripes), 90 = along y (horizontal stripes)"),
        "cycles": Int(0, 64, default=0,
                      doc="0 = use freq; above 0: this many cycles per tile along angle, snapped "
                          "to the nearest integer wave vector (warning W260 says where)"),
        "softness": Float(0.0, 0.5, default=0.0,
                          doc="edge width of saw and square in cycles (0 = one texel, anti-aliased; "
                              "0.1 = soft stripes)"),
    },
    tileable=True, res_stable=True,
    passes=waves_passes, kernels=(WAVES_K,),
    reference="patina.tex.reference.waves:waves",
    ranges={"out": (0.0, 1.0)},
    tests=TestSpec(
        reference_tol=1e-4,  # sin() of the same f32 phase differs by a few ulp per device
        # Hard features (square/saw edges, triangle kinks) on the border column read as a
        # seam to the seam check although the wave wraps exactly; keep fuzzed phases near
        # the default so they stay off it. test_patterns.py checks exact wrap for any phase.
        fuzz_overrides={"phase": lambda rng: float(rng.uniform(0.0, 0.05))}),
    doc="Periodic waves in [0, 1] along an integer wave vector freq=(kx, ky) cycles per tile; "
        "or give angle + cycles and it snaps to the nearest direction that tiles. Use for "
        "stripes, ripples, corrugation, wood-grain bands. Where the features sit, with "
        "t = kx * x + ky * y + phase in cycles (x, y in tile fractions, y down): sine and triangle "
        "peak (1) at t = 1/8 and bottom out (0) at t = 5/8; saw rises from 0 at t = 7/8 to 1 just "
        "before the next 7/8; square is 1 for t from 7/8 to 3/8 (wrapping) and 0 for 3/8 to 7/8. So "
        "two waves with freq k and 2k line up only if their phases are chosen for it: to put peaks "
        "at x = 0, use phase = 0.125 for both.",
)
def waves(ctx, shape, freq, phase, angle, cycles, softness): ...
