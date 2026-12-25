"""rub_off: a thin coat worn away by traffic and weather. Reference and full description: patina/tex/reference/rub_off.py."""

from patina.core.registry import Color, FieldHandle, Float, Gray, Id, Length, Seed, TestSpec, kernel, node
from patina.tex.nodes._histogram import KERNELS as HIST_KERNELS, histogram_levels
from patina.tex.nodes._spatial import BLUR_KERNELS, emit_blur
from patina.tex.nodes.peel_off import AWAY
from patina.tex.reference.rub_off import cells

FIELD = kernel("rub_field", "filter/rub_field.wgsl",
               params=[("tops", "f32"), ("patchy", "f32"), ("patch_cells", "i32"), ("grain_cells", "i32"), ("seed", "u32"), ("has_id", "u32"), ("has_density", "u32")],
               inputs={"height": Gray, "around": Gray, "lv": Color, "id": Id, "density": Gray}, outputs={"dst": Gray})
JOIN = kernel("rub_join", "filter/rub_join.wgsl", params=[("amount", "f32"), ("edge_cells", "i32"), ("seed", "u32"), ("has_area", "u32"), ("has_hole", "u32")],
              inputs={"field": Gray, "lv": Color, "area": Gray, "hole": Gray}, outputs={"dst": Gray})
LAST = kernel("rub_out", "filter/rub_out.wgsl", params=[("thick", "f32")], inputs={"src": Gray, "height": Gray, "around": Gray},
              outputs={"coat": Gray, "thin": Gray, "height": Gray}, neighbourhood=True)


def rub_passes(plan):
    p, W = plan.params, plan.ctx.size[0]
    dummy = {t: FieldHandle("dummy", f"none_{t}", t, (1, 1)) for t in (Gray, Id)}
    height, area, hole, ident, density = (plan.input(n) for n in ("height", "area", "hole", "id", "density"))
    around, away, f, m = (plan.temp(Gray) for _ in range(4))
    emit_blur(plan, height, around, max(0.7 * p["size"], 0.5), "rub_around")
    plan.dispatch(AWAY, params={}, inputs={"height": height, "around": around}, outputs={"dst": away}, label="rub_away")
    lv = histogram_levels(plan, away, 0.7, 0.98)
    plan.dispatch(FIELD, params={"tops": p["tops"], "patchy": p["patchy"], "patch_cells": cells(p["patch"], W), "grain_cells": cells(p["size"], W), "seed": p["seed"],
                                 "has_id": int(ident is not None), "has_density": int(density is not None)},
                  inputs={"height": height, "around": around, "lv": lv, "id": ident or dummy[Id], "density": density or dummy[Gray]}, outputs={"dst": f}, label="rub_field")
    cut = histogram_levels(plan, f, 1.0 - p["amount"], 1.0 - p["amount"])
    soft = dummy[Gray]
    if area is not None:
        soft = plan.temp(Gray)
        emit_blur(plan, area, soft, max(0.6 * p["edge"], 0.5), "rub_area")
    plan.dispatch(JOIN, params={"amount": p["amount"], "edge_cells": cells(2.5 * p["edge"], W), "seed": p["seed"], "has_area": int(area is not None), "has_hole": int(hole is not None)},
                  inputs={"field": f, "lv": cut, "area": soft, "hole": hole or dummy[Gray]}, outputs={"dst": m}, label="rub_join")
    plan.dispatch(LAST, params={"thick": p["thick"]}, inputs={"src": m, "height": height, "around": around},
                  outputs={n: plan.output(n) for n in ("coat", "thin", "height")}, label="rub_out")


@node(
    "rub_off", category="filter", version=1,
    inputs={"height": Gray}, optional_inputs={"area": Gray, "hole": Gray, "id": Id, "density": Gray},
    outputs={"coat": Gray, "thin": Gray, "height": Gray}, default_output="coat",
    params={
        "amount": Float(0.0, 1.0, default=0.25, doc="share of the coat that is worn away, measured over the whole tile (0.1 = a good old marking, 0.4 = worn through, 0.8 = traces)"),
        "size": Length(0.0005, 0.1, default=0.004, doc="width of the stones, bumps or grains whose tops are rubbed bare first"),
        "patch": Length(0.005, 1.0, default=0.08, doc="size of the patches in which more or less of it is left"),
        "tops": Float(0.0, 2.0, default=1.0, doc="how much it goes off high spots first (and with id: off some stones sooner than off others); 0 = anywhere"),
        "patchy": Float(0.0, 2.0, default=0.7, doc="0 = worn evenly, 0.7 = more here than there, 1.5 = whole patches bare, the rest nearly whole"),
        "edge": Length(0.0, 0.1, default=0.006, doc="how ragged the border of area is: 0 = as drawn"),
        "thick": Float(0.0, 1.0, default=0.03, doc="how thick the coat is, in the unit of height"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    passes=rub_passes, kernels=BLUR_KERNELS + HIST_KERNELS + (AWAY, FIELD, JOIN, LAST), reference="patina.tex.reference.rub_off:rub_off",
    ranges={"coat": (0.0, 1.0), "thin": (0.0, 1.0), "height": None},
    tests=TestSpec(reference_tol=2e-4, res_tol_outputs={"coat": 0.025, "thin": 0.025, "height": 0.022},                # measured: 6e-5; grain of the size of a texel at 512
                   skip=("roll",), skip_reason="the patches are anchored to the tile, so rolling the height is not meant to roll them"),
    doc="A thin coat worn away by wheels, feet, hands and weather: road and floor markings, painted concrete, limewash, a dusting, oil film. It goes off the "
        "tops first and stays in the hollows, stone by stone and in patches, down to single grains. coat: 1 = still there, with a crisp border: mix(ground, "
        "paint, p.coat). thin: 0 = full, 1 = nearly through (paler, dirtier). height: the surface with the coat on it, use it in place of the one you gave. "
        "area: where it was painted (a mask from layout or text); its border comes out ragged by edge. hole: aggregate(...).hole or crack_open(...).open: no "
        "coat down there. id: aggregate(...).id: each stone keeps or loses it on its own. density: 1 = worn first, 0 = never. amount is the share worn away over the "
        "whole tile. For a skin that comes off in flakes take peel_off; for both: p.coat * (1 - peel_off(...).gone).",
)
def rub_off(ctx, height, area, hole, id, density, amount, size, patch, tops, patchy, edge, thick, seed): ...


rub_off.decl.atlas_note = "bake the wear per part instead: rub_off reads the neighbourhood across the whole tile"
