"""const_gray: the compiler writes a number used where a field is expected as this node."""

from patina.core.registry import Float, Gray, node
from patina.tex.reference.const import const_gray_range


@node(
    "const_gray", category="math", version=1,
    outputs={"out": Gray},
    params={"value": Float(-1e9, 1e9, default=0.0, doc="the constant")},
    tileable=True, res_stable=True,
    wgsl="math/const_gray.wgsl",
    reference="patina.tex.reference.const:const_gray",
    ranges=const_gray_range,
    doc="A constant Gray field.",
)
def const_gray(ctx, value): ...
