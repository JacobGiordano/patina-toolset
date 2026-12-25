"""crack_open: drawn lines become real cracks. Reference and full description: patina/tex/reference/crack_open.py."""

from patina.core.registry import FieldHandle, Float, Gray, Length, Seed, TestSpec, Vec2, kernel, node
from patina.tex.nodes._spatial import BLUR_KERNELS, JFA_STEP, emit_blur
from patina.tex.reference.jfa import jfa_steps

SEED = kernel("crack_seed", "filter/crack_seed.wgsl", params=[], inputs={"line": Gray}, outputs={"wide": Gray, "dst": Vec2}, neighbourhood=True)
BEND = kernel("crack_bend", "filter/crack_bend.wgsl", params=[("crooked", "f32"), ("s_far", "f32"), ("seed", "u32")],
              inputs={"seeds": Vec2, "wide": Gray, "far_": Gray}, outputs={"dst": Vec2}, neighbourhood=True)
OUT = {"open": Gray, "chip": Gray, "gone": Gray, "height": Gray, "dist": Gray}
OPEN = kernel("crack_open_k", "filter/crack_open.wgsl",
              params=[("width", "f32"), ("reach", "f32"), ("crumb", "f32"), ("web", "f32"), ("crooked", "f32"), ("rough", "f32"), ("seed", "u32"), ("has_where", "u32")],
              inputs={"bent": Vec2, "where_": Gray}, outputs=OUT, neighbourhood=True)


def crack_passes(plan):
    p, line, where = plan.params, plan.input("line"), plan.input("where")
    a, b, bent, wide, far = *(plan.temp(Vec2) for _ in range(3)), *(plan.temp(Gray) for _ in range(2))
    plan.dispatch(SEED, params={}, inputs={"line": line}, outputs={"wide": wide, "dst": a}, label="crack_seed")
    for s in jfa_steps(max(plan.ctx.size)):
        plan.dispatch(JFA_STEP, params={"step": s}, inputs={"src": a}, outputs={"dst": b}, label="crack_near")
        a, b = b, a
    s_far = max(0.5 * p["taper"], 1.0)
    emit_blur(plan, line, far, s_far, "crack_far")
    plan.dispatch(BEND, params={"crooked": p["crooked"], "s_far": s_far, "seed": p["seed"]},
                  inputs={"seeds": a, "wide": wide, "far_": far}, outputs={"dst": bent}, label="crack_bend")
    plan.dispatch(OPEN, params={"has_where": int(where is not None), **{n: p[n] for n in ("width", "reach", "crumb", "web", "crooked", "rough", "seed")}},
                  inputs={"bent": bent, "where_": where or FieldHandle("dummy", "none", Gray, (1, 1))},
                  outputs={n: plan.output(n) for n in OUT}, label="crack_open")


@node(
    "crack_open", category="filter", version=1,
    inputs={"line": Gray}, optional_inputs={"where": Gray},
    outputs=OUT, default_output="open",
    params={
        "width": Length(0.0, 0.05, default=0.004, doc="how wide it opens where the line is 1 (0.5 = half as wide), fraction of the tile width: 5 mm on a 5 m tile = 0.001"),
        "crumb": Length(0.0, 0.05, default=0.006, doc="size of the crumbs that break out of its edges, about the size of the stones or grains in the material; 0 = none"),
        "reach": Length(0.005, 0.5, default=0.06, doc="how far from the line side cracks and hairlines are found; the pieces between them are about as large"),
        "web": Float(0.0, 1.0, default=0.5, doc="how many side cracks and hairlines: 0 = the drawn lines only, 0.3 = plaster, 0.5 = concrete, 1 = tired asphalt"),
        "crooked": Float(0.0, 1.0, default=0.5, doc="how far the crack leaves the drawn line, at every size: 0 = follows it, 0.5 = broken stone, 1 = wanders"),
        "rough": Float(0.0, 1.0, default=0.5, doc="how unevenly it opens and how much crumbles off: 0 = a clean even cut, 0.5 = concrete, asphalt, 1 = falling apart"),
        "taper": Length(0.0, 0.3, default=0.04, doc="over what length it narrows to nothing at a free end"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    passes=crack_passes, kernels=BLUR_KERNELS + (SEED, JFA_STEP, BEND, OPEN), reference="patina.tex.reference.crack_open:crack_open",
    ranges={"open": (0.0, 1.0), "chip": (0.0, 1.0), "gone": (0.0, 1.0), "height": (0.0, 1.0), "dist": (0.0, 0.5)},
    tests=TestSpec(
        reference_tol=1e-4, reference_tie_share={"chip": 5e-4},                 # measured: 4e-5; a crumb right at the reach of the crack holds on one device and not on the other
        skip=("roll", "resolution"),
        skip_reason="the crack is bent by noise anchored to the tile; the input of the resolution check has no lines in it: tests/test_crack_open.py checks that with drawn lines"),
    doc="Turns lines into real cracks. The line can be drawn (layout curves with edge=0, crack_line) or grown (fractures with rough=0, branches=0, "
        "mode=\"network\" or \"lines\"); how bright it is says how wide it opens. It wanders, opens and closes, whole crumbs break out of its edges, side "
        "cracks and a net of hairlines run beside it, it ends in a point. open: 1 in the crack (dark). chip: crumbs broken out beside it, how deep (paler or "
        "dirtier, never as dark as the crack). height: the surface at 0.85, chips, the crack down to 0.1. dist: tile widths to the nearest crack, for dirt, "
        "moss and bleaching along it. gone: for aggregate(gone=): the stones at the edge fall out whole. where (0..1): where there are side cracks. On "
        "stone and concrete use open, chip and height; through asphalt or any other aggregate only gone (and dist).",
)
def crack_open(ctx, line, where, width, crumb, reach, web, crooked, rough, taper, seed): ...


crack_open.decl.atlas_note = "draw the cracks per part instead: crack_open measures the distance to a line across the whole tile"
