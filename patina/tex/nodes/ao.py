"""ao: ambient occlusion of a height field by horizon search."""

from patina.core.registry import Float, Gray, Length, TestSpec, node
from patina.tex.reference.ao import ao_table


def _table(ctx, params):
    return ao_table(params["radius"], params["aspect"])


@node(
    "ao", category="height", version=2,
    inputs={"height": Gray},
    outputs={"out": Gray}, default_output="out",
    params={
        "relief": Float(0.0, 0.5, default=0.02,
                        doc="how tall one height unit is, as a fraction of the tile width "
                            "(use the same value as normal_from_height); larger = darker creases"),
        "radius": Length(0.005, 0.25, default=0.05,
                         doc="how far to look for occluders, as a fraction of the tile width"),
        "aspect": Float(0.01, 100.0, default=1.0,
                        doc="how tall the tile is, divided by how wide it is: 1 for a square tile, 2 for one of 1 m x 2 m. "
                            "material(tile_size=) sets it for the material's own ao"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    wgsl="height/ao.wgsl", entry="main",
    table=_table, table_type="vec4<f32>",
    reference="patina.tex.reference.ao:ao",
    ranges={"out": (0.0, 1.0)},
    # a slope shorter than a texel is not in the picture, so a small one is a little lighter on steep fine relief; a search of
    # every texel differs as much (0.0135 at the default relief, 0.023 at the highest)
    tests=TestSpec(res_tol=0.025),
    doc="Ambient occlusion from a height field: the share of an evenly cloudy sky that is left, 1 = open "
        "(flat ground and peaks), darker in creases and pits. Searches 8 directions out to radius (fraction of the tile), wrapped.",
)
def ao(ctx, height, relief, radius): ...
