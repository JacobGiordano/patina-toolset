"""smoothstep: Soft switch per channel: 0 below lo, 1 above hi, an S-curve between; with hi below lo it falls instead."""

from patina.core.registry import Float, GrayOrColor, Like, node


@node(
    "smoothstep", category="tone", version=2,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "lo": Float(-1000.0, 1000.0, default=0.25,
                    doc="values at or below it become 0 (any number: metres in an asset, e.g. a height)"),
        "hi": Float(-1000.0, 1000.0, default=0.75,
                    doc="values at or above it become 1. Below lo the switch falls: x.smoothstep(0.4, 0.3) is 1 up to 0.3 and 0 from 0.4 on; equal to lo: a hard step"),
    },
    tileable=True, res_stable=True,
    wgsl="tone/smoothstep.wgsl", entry="main",
    reference="patina.tex.reference.tone:smoothstep",
    ranges={"out": (0.0, 1.0)},
    doc="Soft switch per channel: 0 below lo, 1 above hi, an S-curve between; smoothstep(0.4, 0.3) falls, the same as 1 - smoothstep(0.3, 0.4). lo and hi can be any number, so metre-valued fields work directly (prop.position.z.smoothstep(-0.05, 0.08)). Gray or Color; the output has the type of x.",
)
def smoothstep(ctx, x, lo, hi): ...
