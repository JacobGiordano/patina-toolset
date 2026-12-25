"""layout: parts at exact places (girders, plates, rivets, frames, cut-outs). Reference and full description:
patina/tex/reference/layout.py."""

from patina.core.registry import Color, Enum, Float, Gray, Id, Length, Parts, TestSpec, Vec2, node
from patina.tex.reference.layout import table

EXAMPLE = """box 0 0 128 24 h=0.35
box 0 0 128 2 h=0.7
box 0 22 128 24 h=0.7
bar 4 128 124 24 w=20 h=0.3
bar 4 128 124 24 w=3 o=-8 h=0.6
box 128 0 160 128 h=0.4
row 6 6 122 6 step=5.8 r=1.2
row 6 18 122 18 step=5.8 r=1.2
row 133 6 133 122 step=5.8 r=1.2
row 155 6 155 122 step=5.8 r=1.2
curve 214 0 200 60 196 128 w=8 h=0.4
cut disc 144 64 r=6"""


@node(
    "layout", category="pattern", version=1,
    outputs={"height": Gray, "mask": Gray, "id": Id, "edge": Gray, "dots": Gray, "uv": Vec2, "color": Color}, default_output="height",
    params={
        "parts": Parts(EXAMPLE, doc="text in triple quotes, one part per line, later ones lie on top. "
                       "box x0 y0 x1 y1 | bar (or line) x0 y0 x1 y1 .. w= (through 2 or more points, corners mitred; o= moves it sideways: the legs of an angle "
                       "profile) | curve x0 y0 .. w= w2= (smooth through the points; w2 = width at its end) | poly x0 y0 x1 y1 x2 y2 .. | "
                       "disc x y r= | row x0 y0 x1 y1 r= step= or n= (rivets, bolts, slots' ends in a line; stands up=0.12 on what is there, p=dome). "
                       "Options of all: h= height of its top (0..1 of the relief) or up= height above what is under it; "
                       "p=flat, round (half a cylinder) or dome; c=#8a5b42 its colour (output color); e= width of its broken edge; copies= dx= dy= (slats, lattices). "
                       "cut before a part cuts it out: cut box 8 30 120 100. # starts a comment"),
        "units": Float(1.0, 16384.0, default=256.0, doc="the numbers in parts count this many to the tile width: 256 = the texels of a 256 px "
                                                       "original, 1 = fractions of the tile, 200 = cm on a 2 m tile"),
        "wrap": Enum("none", "x", "y", "both", default="none",
                     doc="none: an atlas, what sticks out over the border is cut off; x: a strip that repeats sideways; both: a tile"),
        "edge": Float(0.0, 64.0, default=0.25, doc="how wide the broken edge of a part is, in units, where the line has no e= (0 = sharp)"),
        "rim": Length(0.0, 0.1, default=0.004, doc="how far the output edge reaches in from the outline, fraction of the tile width"),
    },
    tileable=False, res_stable=True,
    wgsl="pattern/layout.wgsl", table=table, table_type="vec4<f32>",
    reference="patina.tex.reference.layout:layout",
    ranges={n: (0.0, 1.0) for n in ("height", "mask", "edge", "dots", "uv")},
    tests=TestSpec(reference_tol=2e-3),
    doc="Parts at exact places, laid over each other: riveted girders, plates, door and window frames, panels, lattices, trims, a texture atlas "
        "that has to match an old one to the pixel. height: how they lie. mask: 1 where there is a part, 0 in the gaps (opacity=x.mask). "
        "id: one per part and per rivet (tile_random gives each its own shade). edge: 1 at a part's outline, 0 further in: bare, chipped edges. "
        "dots: the rivets and other rows. uv: along (x) and across (y) each part, for brush strokes and grain. "
        "color: the c=#rrggbb of each part (white where none is given): boards or bricks that each have the colour of the original. Everything is exact and new: "
        "wear comes from weather(x.height), peel_off, fine_detail.",
)
def layout(ctx, parts, units, wrap, edge, rim): ...
