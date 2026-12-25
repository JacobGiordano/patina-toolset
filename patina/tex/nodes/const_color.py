"""const_color: the compiler writes a colour used where a field is expected as this node."""

from patina.core.registry import Color, ColorParam, node
from patina.tex.reference.const import const_color_range


@node(
    "const_color", category="math", version=1,
    outputs={"out": Color},
    params={"value": ColorParam(default=(0.0, 0.0, 0.0), doc="linear RGB")},
    tileable=True, res_stable=True,
    wgsl="math/const_color.wgsl",
    reference="patina.tex.reference.const:const_color",
    ranges=const_color_range,
    doc="A constant linear Color field (A = 1).",
)
def const_color(ctx, value): ...
