"""wood_grain: timber grain (growth rings, fibres, knots, drying checks), its own on every board.
Reference and full description: patina/tex/reference/wood_grain.py."""

from patina.core.registry import Enum, Float, Gray, Id, Int, Length, Seed, TestSpec, Vec2, node
from patina.tex.reference.wood_grain import DIRECTIONS


@node(
    "wood_grain", category="noise", version=3,
    optional_inputs={"uv": Vec2, "id": Id},
    outputs={"grain": Gray, "height": Gray, "checks": Gray, "knots": Gray}, default_output="grain",
    params={
        "ring_scale": Float(1.0, 40.0, default=10.0,
                            doc="growth rings across one board (without uv: across a quarter of the "
                                "tile); every board differs by about a third. 5-8 = fast-grown pine, "
                                "15-25 = tight old timber"),
        "ring_warp": Float(0.0, 1.0, default=0.35,
                           doc="how much the cut wanders through the rings: longer runs of cathedral "
                               "arches and a livelier grain line (0 = straight lines). It never closes "
                               "rings into blobs"),
        "ring_strength": Float(0.0, 1.0, default=0.6, doc="contrast of the growth rings (0 = fibres only)"),
        "fiber_scale": Int(16, 1024, default=220,
                           doc="fibres across the whole tile (not per board): 200-300 on a 2 m tile, more "
                               "for finer wood; finer ones down to the texel are added"),
        "fiber_strength": Float(0.0, 1.0, default=0.5,
                                doc="contrast of the fibres and dark pores (0.7-1 = weathered, splintery "
                                    "wood; 0.2 = planed)"),
        "splinters": Float(0.0, 1.0, default=0.4,
                           doc="broken, lifted and torn-out fibres between the long lines: 0 = planed and varnished, 0.4 = "
                               "sawn, 1 = grey barn wood. Works on top of fiber_strength"),
        "knots": Float(0.0, 1.0, default=0.2,
                       doc="share of 25 possible knot places per tile that hold a knot (0 = clear wood, "
                           "0.2 = about 5 per tile); the grain flows round each knot"),
        "knot_size": Length(0.002, 0.03, default=0.013,
                            doc="radius of the largest usual knot, fraction of the tile width (most are "
                                "half to three quarters of it; knots are longer along the grain)"),
        "checks": Float(0.0, 1.0, default=0.2,
                        doc="drying splits along the grain: 0 = none, 0.2 = about 10 per tile plus a hundred "
                            "hairlines, 1 = about 50 plus hairlines everywhere (old, sun-dried timber)"),
        "seed": Seed(),
        "direction": Enum(*DIRECTIONS, default="auto",
                          doc="which way the grain runs. auto: along the longer side of each board, read "
                              "from uv (without uv: along x); x or y: across or down the image, for "
                              "boards wider than long or a sheet"),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    wgsl="noise/wood_grain.wgsl", entry="main",
    reference="patina.tex.reference.wood_grain:wood_grain",
    ranges={"grain": (0.0, 1.0), "height": (0.0, 1.0), "checks": (0.0, 1.0), "knots": (0.0, 1.0)},
    tests=TestSpec(
        # noise at up to 4096 cells across (fiber_scale 1024, third octave) plus the knots' shift: one
        # ulp of the coordinate (2.4e-4 cells) moves the value by a few 1e-4
        reference_tol=1e-3,
        # 512 cells and more are a texel or less each at 512 px
        # the fibres go on down to the texel, so a 2048 map holds two octaves that a 512 map cannot: measured
        # 0.0171 (grain) and 0.0088 (height) with the defaults, their means agree to 0.004; without the fibres
        # 0.0008, at fiber_strength=0.6 0.0208, at 1 0.0341: the difference is those octaves and grows with the strength.
        # With splinters 0.0228 (0.4) to 0.0264 (1): their two finest sizes are below a texel at 512
        res_limits={"fiber_scale": 256, "fiber_strength": 0.6},
        res_tol_outputs={"grain": 0.028, "height": 0.014},
        skip=("roll",),
        skip_reason="the grain is anchored to the tile and hashed per id, so rolling uv and id is not "
                    "meant to roll it; tests/test_wood_weld_nodes.py checks the wrap"),
    doc="Wood grain that behaves like timber: a board is a flat cut through a log's growth rings, so it "
        "shows long cathedral arches over the pith and close straight lines beside it, with fibres down to "
        "the texel, pores, knots the grain flows around, and drying splits. Give it the boards: b = planks(...); "
        "w = wood_grain(uv=b.uv, id=b.id). Each id gets its own grain, ring spacing, knots and "
        "splits, cut at the board's edge, and the grain follows the board's longer side. Works with "
        "tiles and ashlar too. grain: 0 = eroded early wood, 1 = raised late wood; use it as the "
        "ramp or mix weight. height: micro relief (splits go to 0), add a little of it to the "
        "board's height: b.height * 0.7 + w.height * 0.3 * (1 - b.gap). checks: mask of the splits. "
        "knots: mask of the knots. Without uv and id the tile is one sheet of straight-grained wood. "
        "Use this instead of sin() or fbm rings, which look like oil on water.",
)
def wood_grain(ctx, uv, id, ring_scale, ring_warp, ring_strength, fiber_scale, fiber_strength, splinters,  # noqa: A002
               knots, knot_size, checks, seed, direction): ...


wood_grain.decl.atlas_note = ("its grain lies along the tile, and an atlas has no tile; make the wood a tiling "
                              "recipe and lay it on the mesh with triplanar(...)")
