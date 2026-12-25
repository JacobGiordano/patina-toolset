"""rotate90: quarter turns of the whole tile."""

from patina.core.registry import GrayOrColor, Int, Like, TestSpec, node


@node(
    "rotate90", category="filter", version=1,
    inputs={"x": GrayOrColor},
    outputs={"out": Like("x")}, default_output="out",
    params={
        "turns": Int(0, 3, default=1, doc="quarter turns clockwise: 1 = 90, 2 = 180, 3 = 270 degrees"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    wgsl="filter/rotate90.wgsl", entry="main",
    reference="patina.tex.reference.rotate90:rotate90",
    ranges={"out": (0.0, 1.0)},
    tests=TestSpec(skip=("roll",), skip_reason="a rotation turns the shift too; "
                                               "tests/test_spatial_nodes.py checks the rotated shift"),
    doc="Rotates the whole tile by turns x 90 degrees clockwise (square tiles). Pixels only: to "
        "rotate a normal map, rotate the height and rebuild the normals.",
)
def rotate90(ctx, x, turns): ...
