"""distance: periodic distance transform of a mask (1+JFA)."""

from patina.core.registry import Enum, Gray, Vec2, kernel, node
from patina.tex.nodes._spatial import JFA_KERNELS, emit_jfa
from patina.tex.reference.jfa import NO_SEED_DISTANCE

JFA_DISTANCE = kernel("jfa_distance", "distance/jfa_distance.wgsl",
                      inputs={"seeds": Vec2}, outputs={"out": Gray})


def _passes(plan):
    seeds = emit_jfa(plan, plan.input("mask"), plan.params["target"] == "off")
    plan.dispatch(JFA_DISTANCE, inputs={"seeds": seeds}, outputs={"out": plan.output("out")},
                  label="jfa_distance")


@node(
    "distance", category="distance", version=1,
    inputs={"mask": Gray},
    outputs={"out": Gray}, default_output="out",
    params={
        "target": Enum("on", "off", default="on",
                       doc="on: distance to the nearest texel where mask >= 0.5 (0 on the mask, "
                           "growing outside it); off: distance to the nearest texel where mask "
                           "< 0.5 (0 outside, growing towards the middle of each shape)"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    passes=_passes, kernels=JFA_KERNELS + (JFA_DISTANCE,),
    reference="patina.tex.reference.jfa:distance",
    ranges={"out": (0.0, float(NO_SEED_DISTANCE))},
    doc="Distance from each texel to the nearest mask texel (mask >= 0.5), in tile widths, "
        "wrapped across the tile edges; at most 0.71. Use remap or levels to turn it into a "
        "0-1 gradient (e.g. distance 0..0.05 for a glow 5% of the tile wide).",
)
def distance(ctx, mask, target): ...
