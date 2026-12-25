"""scatter: stamp a built-in shape or a stamp image N times with random position, size, angle
and value, optionally thinned by a density field.

passes() draws every candidate on the host and builds the per-cell bucket table, so each
texel only visits nearby stamps. The optional density / value_from / stamp inputs stay on the
GPU: the kernel reads them at each stamp's exact centre (no readback). A bound stamp image is
box-reduced first (SCATTER_REDUCE) to about the largest stamp's size on screen.
"""

from patina.core.registry import (Enum, FieldHandle, Float, Gray, Id, Int, Length, Seed, TestSpec,
                                  Vec2, Vec2Param, kernel, node)
from patina.tex.reference import rng
from patina.tex.reference.scatter import (COMBINES, OUTLINES, PROFILES, STAMP_SHAPES, build_table,
                                          natural_reach, natural_strength, scatter_ranges, scatter_stamps, stamp_size)

SCATTER_K = kernel(
    "scatter_k", "pattern/scatter.wgsl",
    params=[("shape", "u32"), ("profile", "u32"), ("combine", "u32"), ("softness", "f32"),
            ("grid", "i32"), ("stamp_grid", "i32"), ("seed_hash", "u32"), ("has_stamp", "u32"),
            ("has_density", "u32"), ("has_value_from", "u32"), ("natural", "f32"), ("reach", "f32")],
    inputs={"stamp": Gray, "density": Gray, "value_from": Gray},
    outputs={"height": Gray, "id": Id, "uv": Vec2}, table="vec4<f32>")

SCATTER_REDUCE = kernel(
    "scatter_reduce", "pattern/scatter_reduce.wgsl", params=[("factor", "i32")],
    inputs={"src": Gray}, outputs={"dst": Gray})


def _dummy(name):
    return FieldHandle("dummy", name, Gray, (1, 1))


def scatter_passes(plan):
    p = plan.params
    ins = {n: plan.input(n) for n in ("stamp", "density", "value_from")}
    stamp = ins["stamp"]
    if stamp is not None:
        S = stamp_size(plan.ctx, p)
        w = plan.ctx.size[0]
        if S < w:
            small = plan.temp(Gray, (S, S))
            plan.dispatch(SCATTER_REDUCE, params={"factor": w // S}, inputs={"src": stamp},
                          outputs={"dst": small}, label="scatter_reduce")
            stamp = small
    st = scatter_stamps(plan.ctx, p, stamp is not None)
    shape = p["shape"]
    k = 0.0 if stamp is not None else natural_strength(p)
    grid, table = build_table(plan.ctx, "stamp" if stamp is not None else shape, p["softness"], st, k)
    plan.dispatch(SCATTER_K, params={
        "shape": STAMP_SHAPES.index(shape), "profile": PROFILES.index(p["profile"]),
        "combine": COMBINES.index(p["combine"]), "softness": float(p["softness"]), "grid": grid,
        "stamp_grid": int(p["stamp_grid"]),
        "seed_hash": int(rng.hash_seed(plan.ctx.seed, p["seed"])),
        "has_stamp": int(stamp is not None), "has_density": int(ins["density"] is not None),
        "has_value_from": int(ins["value_from"] is not None),
        "natural": k, "reach": natural_reach(shape, k)},
        inputs={"stamp": stamp or _dummy("stamp"), "density": ins["density"] or _dummy("density"),
                "value_from": ins["value_from"] or _dummy("value_from")},
        outputs={"height": plan.output("height"), "id": plan.output("id"), "uv": plan.output("uv")},
        table=table,
        label=plan.decl.name)


@node(
    "scatter", category="pattern", version=3,
    optional_inputs={"stamp": Gray, "density": Gray, "value_from": Gray},
    outputs={"height": Gray, "id": Id, "uv": Vec2}, default_output="height",
    params={
        "count": Int(1, 20000, default=200,
                     doc="number of positions tried per tile; with density bound, the number "
                         "kept is lower (count x the mean density)"),
        "evenness": Float(0.0, 1.0, default=0.0,
                          doc="0 = independent random positions (natural clumps and gaps); "
                              "0.3-0.7 = evenly spread but irregular (pebbles, rivets on "
                              "a rough grid); 1 = a regular grid"),
        "shape": Enum(*STAMP_SHAPES, default="disc",
                      doc="disc, square, line (a thin bar, ends tapered; see aspect), star "
                          "(5 points), leaf (almond with a stem, tip along +x; see aspect), "
                          "pebble (a worn round stone), chip (a broken stone or flake with "
                          "flat faces and corners; as a mask: a chip out of paint), footprint "
                          "(shoe sole, toe along +x), tuft (grass tuft seen from above: thin, "
                          "bent blades from the centre, longer towards +x; see aspect). How "
                          "true to life: see outline"),
        "size": Length(0.001, 0.2, default=0.03,
                       doc="stamp radius (half the bar length for line) at scale 1, fraction "
                           "of the tile width"),
        "scale": Vec2Param(0.0, 1.0, default=(0.6, 1.0),
                           doc="random size multiplier range (lo, hi), applied to size"),
        "aspect": Float(0.02, 1.0, default=0.15,
                        doc="line, leaf and tuft: width over length (line: 0.05 = scratch-thin, 1 = "
                            "round dot; leaf: 0.3-0.5; tuft: blade width at its base, 0.03-0.08)"),
        "angle": Float(-180.0, 180.0, default=0.0, doc="base rotation in degrees"),
        "angle_spread": Float(0.0, 360.0, default=360.0,
                              doc="random rotation range in degrees around angle (0 = all "
                                  "aligned, 360 = any direction)"),
        "value": Vec2Param(0.0, 1.0, default=(0.5, 1.0),
                           doc="random height range (lo, hi) of each stamp"),
        "profile": Enum(*PROFILES, default="dome",
                        doc="stamp cross-section: flat (plateau), dome (rounded, pebbles), cone "
                            "(pointed, spikes or dents). A flat stamp is 1 all over its inside, so noise "
                            "added before a threshold only moves its soft rim: for ragged outlines "
                            "(chips, chunks) use cone or dome, whose values fall towards the rim"),
        "softness": Float(0.0, 1.0, default=0.1,
                          doc="edge ramp as a fraction of the stamp's inner radius (0 = one "
                              "texel, anti-aliased)"),
        "combine": Enum(*COMBINES, default="max",
                        doc="max: overlapping stamps keep the highest; add: they pile up "
                            "(height can exceed 1)"),
        "stamp_grid": Int(1, 4, default=1,
                          doc="stamp only: the stamp image holds g x g equal cells (variants) "
                              "and each stamp takes one cell at random"),
        "seed": Seed(),
        "outline": Enum(*OUTLINES, default="auto",
                        doc="natural: no two stamps alike, each bent, broken and grained in its own way down to the "
                            "pixel (stones get faces and worn edges, leaves veins and a curl, straw a bend). clean: "
                            "the exact shape. auto: natural for leaf, pebble, chip, footprint, tuft and line, clean "
                            "for disc, square and star, which are often made things (rivets, holes, printed dots). "
                            "Set natural for disc when it stands for pits, spots, drops or crumbs, and clean for a "
                            "machine-made line or pebble"),
        "rough": Float(0.0, 1.0, default=0.5,
                       doc="natural stamps: how far they depart from the clean shape (0.25 = smooth river pebbles, "
                           "crisp fresh splinters; 0.5 = ordinary; 1 = crumbling lumps; 0 = clean)"),
    },
    tileable=True, res_stable=True,
    passes=scatter_passes, kernels=(SCATTER_K, SCATTER_REDUCE),
    reference="patina.tex.reference.scatter:scatter",
    ranges=scatter_ranges,
    tests=TestSpec(
        reference_tol=1e-4,  # atan2/sqrt of f32 offsets, a few ulp; edge ramps magnify them
        # uv jumps where one stamp's area meets the next (like id, but continuous inside each
        # stamp); box-downsampling a jump is not a resolution effect. Measured 0.020 at 20000
        # stamps per tile (nearly every 512 px texel on a stamp border), 0.0185 at 1000.
        res_tol_outputs={"uv": 0.03},
        # Sparse random stamps: one column (the border) fluctuates past 1.5 x the image mean
        # step by chance whatever the wrap; the stamps wrap exactly (nearest periodic copy).
        # Fuzzing uses dense, small stamps so a column is a fair sample; test_patterns.py
        # checks the border column against the interior columns' spread instead.
        fuzz_overrides={"count": lambda rng: int(rng.integers(300, 1500)),
                        "size": lambda rng: float(rng.uniform(0.005, 0.03))},
        # Placement is anchored to the tile: rolling density or stamp does not roll the stamps.
        # tests/test_wear_nodes.py checks the seam with inputs bound; test_patterns.py the
        # border column without.
        skip=("roll",),
        skip_reason="stamp positions are anchored to the tile, so rolling an optional input "
                    "is not meant to roll the output; tests/test_wear_nodes.py checks the seam "
                    "with density and stamp bound"),
    doc="Scatters count copies of a shape over the tile at random positions, sizes, angles and "
        "heights, wrapped across the border. height: the stamps (0 between them); id: 1 + stamp "
        "index of the highest stamp, 0 where none; uv: position inside the highest stamp, "
        "rotated with it (x along the stamp, y across, 0 at its centre, about -1..1 over its "
        "size, following the bend of a natural leaf or line; (0, 0) where none), so detail drawn from uv (a leaf's midrib abs(uv.y), tread "
        "bars, stone facets) turns with each stamp. Use for pebbles, rivets, spots, debris, "
        "dents (1 - height). Stones, leaves, straw and tufts are drawn as found in nature, every one different; "
        "outline=\"clean\" gives the exact shapes, outline=\"natural\" also breaks up disc, square and star. Grass and straw: shape=\"tuft\" (clumps of blades; angle_spread=360 for upright tufts, a narrow "
        "spread for tufts all blown one way), or shape=\"line\" with aspect 0.03 and a narrow angle_spread "
        "for loose straw. Stamps under two texels wide (line, leaf, tuft: 2 x size x aspect) are "
        "drawn two texels wide and fainter, so a mask cut from them covers a different share at "
        "another render size; the readout notes it. Optional inputs, read at each stamp's centre: density (Gray 0..1) "
        "keeps a stamp with that probability (so stamps thin out instead of being cut in "
        "half): count stays the number tried, about count x the density's mean are kept, so a "
        "density that is 0.05 on average keeps 1 in 20 (count=30 gives 1 or 2 stamps): raise "
        "count by the same factor; value_from multiplies its value. stamp (Gray) draws that image instead of the "
        "built-in shape (shape, profile, softness and aspect are then ignored): the whole "
        "input tile becomes one stamp 2 x size wide, rotated, and outside it is 0, so draw "
        "the stamp fading to 0 at its border; keep scale lo at or above half of hi, smaller "
        "copies may shimmer. stamp_grid splits the image into g x g variants. A clean disc and, "
        "without density, even placement read as computer-made on worn surfaces. Guarantee: stamp k's position and its random "
        "size factor, angle and value draw depend only on the recipe seed, seed, count and "
        "evenness, so two scatters with those equal place the same stamps at the same spots with "
        "the same ids, whatever their shape, size, scale, value, profile, stamp or other settings "
        "(a vein stamp over a leaf stamp lines up); with the same density field they keep the same "
        "stamps.",
)
def scatter(ctx, stamp, density, value_from, count, evenness, shape, size, scale, aspect, angle,
            angle_spread, value, profile, softness, combine, stamp_grid, seed, outline, rough): ...

