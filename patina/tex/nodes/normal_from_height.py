"""normal_from_height: tangent-space normal map from a height field."""

from patina.core.registry import Color, Enum, Float, Gray, node


@node(
    "normal_from_height", category="height", version=2,
    inputs={"height": Gray},
    outputs={"out": Color}, default_output="out",
    params={
        "relief": Float(0.0, 0.5, default=0.02,
                        doc="how tall one height unit is, as a fraction of the tile width; "
                            "0.02 makes a 0-to-1 bump 2% of the tile tall. Larger = stronger normals"),
        "convention": Enum("gl", "dx", default="gl",
                           doc="gl (OpenGL, green = up; Remix and Blender) or dx (DirectX, green = down)"),
        "aspect": Float(0.01, 100.0, default=1.0,
                        doc="how tall the tile is, divided by how wide it is: 1 for a square tile, 2 for one of 1 m x 2 m. "
                            "material(tile_size=) sets it for the material's own normals"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    wgsl="height/normal_from_height.wgsl", entry="main",
    reference="patina.tex.reference.normal_from_height:normal_from_height",
    ranges={"out": (0.0, 1.0)},
    doc="Normal map (encoded 0-1 RGB) from a height field, wrapped. "
        "relief sets how tall one height unit is (fraction of the tile width); the strength is "
        "the same at every resolution. A raised bump is red on its right and green on its top (gl).",
)
def normal_from_height(ctx, height, relief, convention): ...
