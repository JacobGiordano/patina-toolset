"""water_stains: rain and grime that ran down a wall. Reference and full description: patina/tex/reference/water_stains.py."""

from patina.core.registry import FieldHandle, Float, Gray, Length, Seed, TestSpec, kernel, node
from patina.tex.reference.water_stains import plan_numbers

FALL = kernel("water_fall", "filter/water_fall.wgsl", params=[("step", "i32"), ("f", "i32"), ("length", "f32"), ("width", "f32"), ("uneven", "f32"), ("seed", "u32")],
              inputs={"src": Gray}, outputs={"dst": Gray}, neighbourhood=True)
SHAPE = ("length", "width", "speck", "strength", "streaky", "uneven", "grain", "wander")
STAIN = kernel("water_stains", "filter/water_stains.wgsl",
               params=[("spread", "vec2<f32>")] + [(n, "f32") for n in SHAPE] + [("f", "i32"), ("ly", "i32"), ("g", "i32"), ("seed", "u32"),
                       ("has_source", "u32"), ("has_amount", "u32"), ("has_surface", "u32")],
               inputs={"fall": Gray, "amount": Gray, "surface": Gray}, outputs={"out": Gray, "growth": Gray, "wet": Gray}, neighbourhood=True)


def stain_passes(plan):
    p, none = plan.params, FieldHandle("dummy", "none", Gray, (1, 1))
    source, amount, surface = (plan.input(n) for n in ("source", "amount", "surface"))
    num = plan_numbers(p, plan.ctx.size)
    if source is not None:
        fall, step = plan.temp(Gray), 0
        while step < plan.ctx.size[1]:
            dst = plan.temp(Gray)
            plan.dispatch(FALL, params={"step": step, "f": num["f"], "length": p["length"], "width": p["width"], "uneven": p["uneven"], "seed": p["seed"]},
                          inputs={"src": fall if step else source}, outputs={"dst": dst}, label=f"water_fall_{step}")
            fall, step = dst, max(2 * step, 1)
    plan.dispatch(STAIN, params={**{n: p[n] for n in SHAPE}, **num, "seed": p["seed"], "has_source": int(source is not None),
                                 "has_amount": int(amount is not None), "has_surface": int(surface is not None)},
                  inputs={"fall": fall if source is not None else none, "amount": amount or none, "surface": surface or none},
                  outputs={n: plan.output(n) for n in STAIN.outputs}, label="water_stains")


@node(
    "water_stains", category="filter", version=1,
    optional_inputs={"source": Gray, "amount": Gray, "surface": Gray},
    outputs=dict(STAIN.outputs), default_output="out",
    params={
        "length": Length(0.01, 2.0, default=0.35, doc="how far the water runs down on average, fraction of the tile width"),
        "strength": Float(0.0, 1.0, default=0.7, doc="how dark it is at the source: the share of the wall that is covered there"),
        "width": Length(0.002, 0.3, default=0.055, doc="the broadest runs, fraction of the tile width; there are finer ones down to a twentieth of it"),
        "streaky": Float(0.0, 1.0, default=0.5, doc="0 = one even film, 0.5 = weathered wall, 1 = separate hard streaks"),
        "uneven": Float(0.0, 1.0, default=0.5, doc="how much runs differ in length and weight, a few heavy ones go far"),
        "grain": Float(0.0, 1.0, default=0.5, doc="how much it breaks up into specks and pores: 0 = airbrushed, 0.5 = concrete, plaster, 1 = coarse"),
        "speck": Length(0.001, 0.1, default=0.012, doc="the largest specks, fraction of the tile width"),
        "wander": Float(0.0, 1.0, default=0.3, doc="how much the runs sway: 0 = plumb on a smooth wall, 1 = over rough stone"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True,
    passes=stain_passes, kernels=(FALL, STAIN),
    reference="patina.tex.reference.water_stains:water_stains",
    ranges={n: (0.0, 1.0) for n in STAIN.outputs},
    tests=TestSpec(
        reference_tol=1e-3,
        # specks and streaks one texel wide at 512; measured, the worst case of each: out 0.0221, growth 0.0347, the means the same to 0.002
        res_tol_outputs={"out": 0.025, "growth": 0.039},
        skip=("roll",), skip_reason="runs, specks and the top edge are anchored to the tile, so rolling the source is not meant to roll them; "
                                    "tests/test_concrete.py checks that runs go on over the border"),
    doc="Rain, soot, algae and rust that ran down a wall: dark at the top edge, in runs of every width, each with an end of its own, where it breaks up into "
        "specks instead of fading as if airbrushed. Without inputs the water comes over the top edge (a wall that ends there: material(tile=\"x\")). source: a mask of the "
        "places it runs from, ledges, joints, tie holes, bolts (soft or narrow marks give weaker, tapering runs), for walls that tile both ways. amount: 0..1, the share that is "
        "stained here, instead of strength and length: a coarse table measured in a photo, as boxes in a layout, will do; the mean comes out as asked for. "
        "surface: the tone of the material under it: dirt settles in its pores first. out: the stain, for the colour: mix(grey, dark, w.out) (dark = the wet "
        "or grown-over material, never black). growth: the specked part alone, for moss and algae. wet: 1 at the source to 0 at the end of each run (rust paler "
        "at the end, damp = smoother). Thin single drips below a bolt: trickle; dirt from the height of a whole wall: weather.",
)
def water_stains(ctx, source, amount, surface, length, strength, width, streaky, uneven, grain, speck, wander, seed): ...
