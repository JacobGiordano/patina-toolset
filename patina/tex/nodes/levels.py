"""levels: input/output range remap with gamma (exemplar point filter; polymorphic Gray or Color)."""

from patina.core.registry import Float, GrayOrColor, Like, node
from patina.tex.reference.levels import levels_range


@node(
    "levels", category="tone", version=1,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "in_lo": Float(-1000.0, 1000.0, default=0.0,
                       doc="input value that maps to out_lo (any number: metres in an asset)"),
        "in_hi": Float(-1000.0, 1000.0, default=1.0, doc="input value that maps to out_hi"),
        "gamma": Float(0.1, 10.0, default=1.0, doc="midtone curve; above 1 brightens"),
        "out_lo": Float(0.0, 1.0, default=0.0, doc="output for inputs at or below in_lo"),
        "out_hi": Float(0.0, 1.0, default=1.0, doc="output for inputs at or above in_hi"),
    },
    tileable=True, res_stable=True,
    wgsl="tone/levels.wgsl", entry="main",
    reference="patina.tex.reference.levels:levels",
    ranges=levels_range,
    doc="Remaps x: values from in_lo to in_hi stretch to out_lo..out_hi (clamped), with a gamma curve. "
        "in_lo and in_hi can be any number (metres in an asset: prop.position.z.levels(-0.05, 0.1)); "
        "out_lo and out_hi stay 0..1. Gray or Color (each channel the same way); the output has the type of x.",
)
def levels(ctx, x, in_lo, in_hi, gamma, out_lo, out_hi): ...
