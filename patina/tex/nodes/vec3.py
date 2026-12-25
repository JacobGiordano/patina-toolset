"""vec3: three gray fields as the components of a Vec3 field."""

from patina.core.registry import Gray, Vec3, node


@node(
    "vec3", category="math", version=1,
    inputs={"x": Gray, "y": Gray, "z": Gray},
    outputs={"out": Vec3}, default_output="out",
    params={},
    tileable=True, res_stable=True,
    wgsl="math/vec3.wgsl", entry="main",
    reference="patina.tex.reference.vec3:vec3",
    ranges=None,
    doc="Builds a Vec3 field from three Gray fields (x, y and z, not clamped). In an asset, stretch the "
        "position before a 3D noise to make streaks: p = prop.position, then "
        "fbm3d(vec3(p.x, p.y, p.z * 0.08), scale=40) runs in long vertical streaks (12 times longer than "
        "wide), continuous across UV cuts. On faces looking along the stretched axis (tops and bottoms for "
        "a z stretch) the noise is not stretched across the face and shows as blotches: mask those faces "
        "out with (1 - abs(prop.normal_ws.z).smoothstep(0.5, 0.8)).",
)
def vec3(ctx, x, y, z): ...
