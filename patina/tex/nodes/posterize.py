"""posterize: Cuts each channel into `steps` flat bands (0, 1/(steps-1), ..., 1)."""

from patina.core.registry import GrayOrColor, Int, Like, TestSpec, node


@node(
    "posterize", category="tone", version=1,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "steps": Int(2, 256, default=4, doc="number of output levels, from 0 to 1 inclusive"),
    },
    tileable=True, res_stable=True,
    wgsl="tone/posterize.wgsl", entry="main",
    reference="patina.tex.reference.tone:posterize",
    ranges={"out": (0.0, 1.0)},
    # Flat bands with hard steps between them: the 2048 box average blurs each step (about 0.03
    # mean at the harness's 16-32 cycle input). Not a texel-size bug.
    tests=TestSpec(res_tol=0.05, res_rel_tol=0.4),
    doc="Cuts each channel into `steps` flat bands (0, 1/(steps-1), ..., 1). Gray or Color; the output has the type of x. "
        "It floors, it does not round: the input 0..1 is cut into steps equal bands, each 1/steps "
        "wide, and band k (x from k/steps up to (k+1)/steps) becomes k/(steps-1); x = 1 stays in the "
        "top band, values outside 0..1 go to the end bands. So the output levels are 1/(steps-1) "
        "apart but the input bands are 1/steps wide, and x - posterize(x) is not a saw-tooth around "
        "0. A saw-tooth 0..1 inside each band (to shade every terrace): x * steps - posterize(x) * "
        "(steps - 1).",
)
def posterize(ctx, x, steps): ...
