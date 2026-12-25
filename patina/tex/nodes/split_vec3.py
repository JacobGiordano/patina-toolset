"""split_vec3: the x, y and z components of a Vec3 field as three gray fields."""

from patina.core.registry import Gray, Vec3, node


@node(
    "split_vec3", category="math", version=1,
    inputs={"v": Vec3},
    outputs={"x": Gray, "y": Gray, "z": Gray}, default_output="x",
    params={},
    tileable=True, res_stable=True,
    wgsl="math/split_vec3.wgsl", entry="main",
    reference="patina.tex.reference.vec3:split_vec3",
    ranges=None,
    doc="Splits a Vec3 field into its x, y and z components, each a Gray field, passed through unchanged "
        "(not clamped). In an asset: split_vec3(prop.position).z is the height above the ground in metres "
        "(rust at the bottom, dust lines, streaks that start under a rim), split_vec3(prop.normal_ws).z is "
        "1 on faces looking up, -1 on faces looking down (dust on top, grime under ledges).",
)
def split_vec3(ctx, v): ...
