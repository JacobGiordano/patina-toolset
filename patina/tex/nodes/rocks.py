"""rocks: broken stones of every size, lying as they fell. Reference and full description: patina/tex/reference/rocks.py."""

from patina.core.registry import FieldHandle, Float, Gray, Id, Length, Seed, TestSpec, Vec2, kernel, node
from patina.tex.reference.rocks import build_table, layers_of

ROCKS = kernel(
    "rocks_k", "pattern/rocks.wgsl",
    params=[("size", "f32"), ("smallest", "f32"), ("chunky", "f32"), ("rough", "f32"), ("rounding", "f32"), ("seed", "u32"),
            ("layers", "u32"), ("has_density", "u32")],
    inputs={"density": Gray}, outputs={"height": Gray, "id": Id, "face": Id, "ground": Gray, "large": Gray, "uv": Vec2}, table="vec4<f32>")


def rocks_passes(plan):
    p, density = plan.params, plan.input("density")
    layers = layers_of(plan.ctx, p)
    plan.dispatch(ROCKS, params={**{n: p[n] for n in ("size", "smallest", "chunky", "rough", "rounding", "seed")},
                                 "layers": len(layers), "has_density": int(density is not None)},
                  inputs={"density": density or FieldHandle("dummy", "density", Gray, (1, 1))},
                  outputs={n: plan.output(n) for n in ROCKS.outputs}, table=build_table(layers), label="rocks")


@node(
    "rocks", category="pattern", version=3,
    optional_inputs={"density": Gray},
    outputs={"height": Gray, "id": Id, "face": Id, "ground": Gray, "large": Gray, "uv": Vec2}, default_output="height",
    params={
        "size": Length(0.004, 0.2, default=0.06, doc="radius of the largest stones, fraction of the tile width (12 cm on a 2 m tile = 0.06)"),
        "smallest": Length(0.0015, 0.1, default=0.004,
                           doc="radius of the smallest stones: every size between the two is there. Near size = stones of one "
                               "size; 0.002-0.004 = down to gravel"),
        "large": Float(0.0, 1.0, default=0.1, doc="how many of the large ones: 0 = a few in much gravel, 0.1 = natural rocky ground, "
                                                  "0.5-1 = a pile of large stones, gravel only in the gaps"),
        "amount": Float(0.0, 1.0, default=0.95, doc="how full the ground is: 0.95 = stone on stone, 0.3 = loose stones on soil"),
        "patchy": Float(0.0, 1.0, default=0.7, doc="0 = strewn evenly; 1 = heaps, where stones lie on each other, and patches between them with nothing but fines"),
        "chunky": Float(0.0, 1.0, default=0.45, doc="0 = flat slabs and shingle, 0.45 = broken rock, 1 = blocks that stand out"),
        "rough": Float(0.0, 1.0, default=0.5, doc="relief of the broken faces: 0 = smooth, 0.5 = split stone, 1 = coarse"),
        "rounding": Float(0.0, 1.0, default=0.0, doc="0 = sharp edges, freshly broken; 0.3 = worn; 0.8 = river pebbles"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    passes=rocks_passes, kernels=(ROCKS,),
    reference="patina.tex.reference.rocks:rocks",
    ranges={n: (0.0, 1.0) for n in ("height", "ground", "large", "uv")},
    # ground, large and uv jump at every outline (as scatter's uv does), and the gaps between gravel are a texel wide. Their means
    # are the same at 256, 512 and 1024 (ground 0.140 0.144 0.145, large 0.307, uv 0.502) and the difference halves with each
    # doubling (0.103 0.058, 0.042 0.023, 0.034 0.019). height keeps the normal limits.
    tests=TestSpec(reference_tol=4e-3, res_tol_outputs={"ground": 0.08, "large": 0.03, "uv": 0.03}, skip=("roll",),
                   skip_reason="the stones are anchored to the tile, so rolling density is not meant to roll them"),
    doc="Rocky ground, scree, crushed stone, rubble, gravel, a river bed: broken solids with facets and edges, each tilted its "
        "own way, packed from large to small, the higher ones hiding what lies behind them. For stones laid in mortar take "
        "masonry(style=\"rubble\"); for flat stamps scatter. height: with relief = size the proportions are true. id: one per "
        "stone (tile_random for its shade, fine_detail(id=) for its grain). face: one per broken face of a stone "
        "(tile_random(face): a stained old face beside a fresh break, paler or darker by a little). ground: 1 where the soil shows. large: 0 = the "
        "smallest, 1 = the largest stones (lichen, veins and dust belong on the large ones). uv: position on the stone, turned "
        "with it. density (Gray): share of stones that stay, read at each stone's middle: keep them off a path, pile them at a "
        "wall. Fill the gaps with a layer of soil, sand, snow or water by height (height_max).",
)
def rocks(ctx, density, size, smallest, large, amount, patchy, chunky, rough, rounding, seed): ...
