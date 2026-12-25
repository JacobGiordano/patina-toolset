"""Hidden atlas nodes of the layer stack: ``atlas_normal`` and
``atlas_fill``.

The stack expansion (``patina/core/stack.py``) emits them for atlas materials (``wrap=False``):
``atlas_normal`` turns the final height (metres) into the tangent-space normal in the frame the
Remix runtime builds per triangle, ``atlas_fill`` fills the gutter of every channel with the value of
the nearest covered texel. In a tiling document they do nothing useful (no islands: the normal is
flat and the fill keeps every texel), which is what the property harness sees; their atlas
behaviour is tested against the numpy references in ``tests/test_atlas.py``.
"""

from patina.core.registry import Gray, Like, Numeric, Vec3, kernel, node
from patina.tex.atlas_modes import FILL_KERNELS, emit_atlas_fill

A_NORMAL = kernel("atlas_normal", "atlas/normal.wgsl",
                  inputs={"height": Gray, "frame_t": Vec3, "frame_b": Vec3, "normal_ws": Vec3},
                  outputs={"out": Vec3}, neighbourhood=True)


def _normal(plan):
    plan.dispatch(A_NORMAL, inputs={n: plan.input(n) for n in ("height", "frame_t", "frame_b", "normal_ws")},
                  outputs={"out": plan.output("out")}, label="atlas_normal")


def _fill(plan):
    emit_atlas_fill(plan, plan.input("x"), plan.output("out"))


@node(
    "atlas_normal", category="mesh", version=1, hidden=True,
    inputs={"height": Gray, "frame_t": Vec3, "frame_b": Vec3, "normal_ws": Vec3},
    outputs={"out": Vec3},
    tileable=True, res_stable=True, neighbourhood=True,
    passes=_normal, kernels=(A_NORMAL,),
    reference="patina.tex.reference.atlas:atlas_normal_node",
    doc="Atlas material normal: tangent-space (DirectX) normal of a height in metres, in the "
        "runtime's per-triangle tangent frame (frame_t, frame_b: dP per texel along x and y).",
)
def atlas_normal(ctx, height, frame_t, frame_b, normal_ws): ...


@node(
    "atlas_fill", category="mesh", version=1, hidden=True,
    inputs={"x": Numeric}, outputs={"out": Like("x")},
    tileable=True, res_stable=True, neighbourhood=True,
    passes=_fill, kernels=FILL_KERNELS,
    reference="patina.tex.reference.atlas:atlas_fill_node",
    doc="Gutter fill: gutter texels take the value of the nearest covered texel (jump flood).",
)
def atlas_fill(ctx, x): ...


atlas_normal.decl.atlas = _normal
atlas_normal.decl.atlas_kernels = ()
atlas_fill.decl.atlas = _fill
