"""aggregate: broken stone held in a binder. Reference and full description: patina/tex/reference/aggregate.py."""

from patina.core.registry import Color, FieldHandle, Float, Gray, Id, Length, Seed, TestSpec, kernel, node
from patina.tex.reference.aggregate import sizes

START = kernel("aggregate_start", "pattern/aggregate_start.wgsl", params=[], inputs={}, outputs={"next": Color, "number": Id})
LAY = kernel(
    "aggregate_lay", "pattern/aggregate_lay.wgsl",
    params=[("radius", "f32"), ("share", "f32"), ("proud", "f32"), ("angular", "f32"), ("rough", "f32"), ("cells", "i32"), ("first", "u32"), ("level", "u32"),
            ("seed", "u32"), ("has_gone", "u32"), ("has_expose", "u32")],
    inputs={"state": Color, "ident": Id, "gone": Gray, "expose": Gray}, outputs={"next": Color, "number": Id}, neighbourhood=True)
OUT = {"height": Gray, "id": Id, "stone": Gray, "hole": Gray}
LAST = kernel(
    "aggregate_out", "pattern/aggregate_out.wgsl",
    params=[("size", "f32"), ("smallest", "f32"), ("proud", "f32"), ("rough", "f32"), ("depth", "f32"), ("seed", "u32"), ("has_gone", "u32"), ("has_expose", "u32")],
    inputs={"state": Color, "ident": Id, "gone": Gray, "expose": Gray}, outputs=OUT)


def aggregate_passes(plan):
    p, w = plan.params, plan.ctx.size[0]
    dummy = FieldHandle("dummy", "none", Gray, (1, 1))
    gone, expose = plan.input("gone"), plan.input("expose")
    more = {"gone": gone or dummy, "expose": expose or dummy}
    has = {"has_gone": int(gone is not None), "has_expose": int(expose is not None)}
    a, b = ((plan.temp(Color), plan.temp(Id)) for _ in range(2))
    plan.dispatch(START, params={}, inputs={}, outputs=dict(zip(START.outputs, a)), label="aggregate_start")
    for level in sizes(p["size"] / w, p["smallest"] / w, p["amount"], p["large"], w):
        plan.dispatch(LAY, params={**level, **has, **{n: p[n] for n in ("proud", "angular", "rough", "seed")}},
                      inputs={"state": a[0], "ident": a[1], **more}, outputs=dict(zip(LAY.outputs, b)), label="aggregate_lay")
        a, b = b, a
    plan.dispatch(LAST, params={**has, **{n: p[n] for n in ("size", "smallest", "proud", "rough", "depth", "seed")}},
                  inputs={"state": a[0], "ident": a[1], **more}, outputs={n: plan.output(n) for n in OUT}, label="aggregate_out")


@node(
    "aggregate", category="pattern", version=1,
    optional_inputs={"gone": Gray, "expose": Gray},
    outputs=OUT, default_output="height",
    params={
        "size": Length(0.001, 0.2, default=0.012, doc="width of the largest stones, fraction of the tile width (11 mm on a 5 m tile = 0.0022)"),
        "smallest": Length(0.0005, 0.1, default=0.004, doc="width of the smallest stones: every size between the two is there"),
        "amount": Float(0.0, 1.0, default=0.9, doc="how full of stones it is: 0.9 = stone on stone (asphalt), 0.4 = single ones in much binder"),
        "large": Float(0.0, 1.0, default=0.5, doc="how many of the large ones: 0.1 = a few among fine ones, 1 = as many as there is room for"),
        "proud": Float(0.0, 1.0, default=0.4, doc="how far the stones stand out of the binder: 0 = ground flush (terrazzo), 0.4 = worn asphalt, 1 = chippings, exposed aggregate"),
        "angular": Float(0.0, 1.0, default=1.0, doc="1 = crushed stone with broken faces, 0 = round river gravel"),
        "rough": Float(0.0, 1.0, default=0.5, doc="how rough faces, outlines and binder are: 0 = ground and polished, 0.5 = broken stone, sandy binder"),
        "depth": Float(0.0, 1.0, default=1.0, doc="how deep the holes and cracks of gone are"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    passes=aggregate_passes, kernels=(START, LAY, LAST), reference="patina.tex.reference.aggregate:aggregate",
    ranges={n: (0.0, 1.0) for n in ("height", "stone", "hole")},
    tests=TestSpec(
        reference_tol=1e-3,                                                     # measured: 4e-4 in stone on a graphics card, 4e-5 elsewhere
        res_rel_tol=0.35, res_tol_outputs={"stone": 0.16},                      # the smallest stones are 2 texels wide at 512; tests/test_aggregate.py checks larger ones
        skip=("roll",), skip_reason="the stones lie at places of their own; gone and expose only decide what becomes of them"),
    doc="Broken stone in a binder: asphalt, exposed aggregate concrete, terrazzo, chippings, resin gravel, a gravel bed. Stones of every size from size down to "
        "smallest, small ones only where the large ones leave room, each with straight breaks, its own lean and its own number; none is ever cut by another. "
        "height: the binder lies at 0.6; relief = 2 x size is true to scale (relief in tile widths). id: one per stone, 0 = binder: colour each stone with "
        "tile_random(a.id).value into a ramp with few dark, few pale ones. stone: 1 where stone shows, 0 = binder. hole: how deep a gap is (0.65 = one stone is "
        "missing, 1 = down in a crack): dark, rough, no paint. gone (0..1): stones that have fallen out, always whole ones: 0.2 = a fifth of them, above 0.5 the "
        "binder goes too, 1 = an open crack; give it crack_open(...).gone and the crack gets the ragged edge of the stones. expose (0..1): times proud, stone by "
        "stone: 0 = polished wheel track, 1 = weathered. For loose stones that lie on each other take rocks.",
)
def aggregate(ctx, gone, expose, size, smallest, amount, large, proud, angular, rough, depth, seed): ...
