"""blend: image-editor blend modes of a top field over a base field, with opacity and an optional mask."""

from patina.core.registry import Enum, Float, Gray, GrayOrColor, Like, node
from patina.tex.reference.colour import BLEND_MODES, blend_range


@node(
    "blend", category="colour", version=1,
    inputs={"base": GrayOrColor, "top": GrayOrColor},
    optional_inputs={"mask": Gray},
    outputs={"out": Like("base", "top")}, default_output="out",
    params={
        "mode": Enum(*BLEND_MODES, default="normal",
                     doc="how top combines with base (as in image editors)"),
        "opacity": Float(0.0, 1.0, default=1.0, doc="strength of the top layer; 0 leaves base unchanged"),
    },
    tileable=True, res_stable=True,
    wgsl="colour/blend.wgsl", entry="main",
    reference="patina.tex.reference.colour:blend",
    ranges=blend_range,
    doc="Puts top over base with an image-editor blend mode, scaled by opacity and the optional mask. "
        "Results are not clamped (add can exceed 1, subtract can go below 0). Gray or Color.",
)
def blend(ctx, base, top, mask, mode, opacity): ...
