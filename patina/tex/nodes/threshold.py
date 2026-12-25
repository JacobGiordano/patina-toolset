"""threshold: Hard switch per channel: 1 where x >= level, else 0. Use smoothstep for a soft edge."""

from patina.core.registry import Float, GrayOrColor, Like, TestSpec, node


@node(
    "threshold", category="tone", version=1,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "level": Float(-1000.0, 1000.0, default=0.5,
                       doc="values at or above it become 1, below it 0 (any number: metres in an asset)"),
    },
    tileable=True, res_stable=True,
    wgsl="tone/threshold.wgsl", entry="main",
    reference="patina.tex.reference.tone:threshold",
    ranges={"out": (0.0, 1.0)},
    # A hard step: at 2048 the box average of an edge is a grey texel, at 512 it is 0 or 1, so the
    # harness's 16-32 cycle input (many edges) differs by about 0.03 mean. Not a texel-size bug.
    tests=TestSpec(res_tol=0.05, res_rel_tol=0.4),
    doc="Hard switch per channel: 1 where x >= level, else 0. Use smoothstep for a soft edge. Gray or Color; the output has the type of x.",
)
def threshold(ctx, x, level): ...
