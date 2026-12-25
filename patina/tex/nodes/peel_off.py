"""peel_off: a thin hard skin that comes off in torn flakes: paint, plaster, limewash, enamel, the fired skin of a brick. Reference and
full description: patina/tex/reference/peel_off.py."""

from patina.core.registry import Color, Enum, FieldHandle, Float, Gray, Id, Length, Seed, TestSpec, kernel, node
from patina.tex.nodes._histogram import KERNELS as HIST_KERNELS, histogram_levels
from patina.tex.nodes._spatial import BLUR_KERNELS, emit_blur
from patina.tex.reference.peel_off import cells

AWAY = kernel("peel_away", "filter/peel_away.wgsl", params=[], inputs={"height": Gray, "around": Gray}, outputs={"dst": Gray})
FIELD = kernel("peel_field", "filter/peel_field.wgsl",
               params=[("seed", "u32"), ("has_id", "u32"), ("has_height", "u32"), ("has_density", "u32"), ("nx", "i32"), ("ny", "i32"),
                                                      ("rough", "f32"), ("edges", "f32")],
               inputs={"id": Id, "height": Gray, "around": Gray, "density": Gray, "lv": Color}, outputs={"dst": Gray, "piece": Id})
CUT = kernel("peel_cut", "filter/peel_cut.wgsl", params=[("amount", "f32")], inputs={"src": Gray, "lv": Color}, outputs={"dst": Gray}, neighbourhood=True)
PROFILE = kernel("peel_profile", "filter/peel_profile.wgsl", params=[("seed", "u32"), ("has_id", "u32"), ("nx", "i32"), ("ny", "i32"), ("curl", "f32")],
                 inputs={"id": Id, "cut": Gray, "soft": Gray, "own": Id}, outputs={"gone": Gray, "edge": Gray, "height": Gray, "piece": Id})


def peel_passes(plan):
    p, (nx, ny) = plan.params, cells(plan.params, plan.ctx.size)
    height, ident, density = plan.input("height"), plan.input("id"), plan.input("density")
    none = FieldHandle("dummy", "none", Gray, (1, 1))
    around, lv = none, FieldHandle("dummy", "lv", Color, (1, 1))
    if height is not None:
        around, away = plan.temp(Gray), plan.temp(Gray)
        emit_blur(plan, height, around, 0.5 * p["size"], "peel_around")
        plan.dispatch(AWAY, params={}, inputs={"height": height, "around": around}, outputs={"dst": away}, label="peel_away")
        lv = histogram_levels(plan, away, 0.7, 0.98)
    one = {"seed": p["seed"], "has_id": int(ident is not None), "nx": nx, "ny": ny}
    unit = ident or FieldHandle("dummy", "id", Id, (1, 1))
    f, own, cut, soft = plan.temp(Gray), plan.temp(Id), plan.temp(Gray), plan.temp(Gray)
    plan.dispatch(FIELD, params={**one, "has_height": int(height is not None), "has_density": int(density is not None), "rough": p["rough"], "edges": p["edges"]},
                  inputs={"id": unit, "height": height or none, "around": around, "density": density or none, "lv": lv},
                  outputs={"dst": f, "piece": own}, label="peel_field")
    level = histogram_levels(plan, f, 1.0 - p["amount"], 1.0 - p["amount"])
    plan.dispatch(CUT, params={"amount": p["amount"]}, inputs={"src": f, "lv": level}, outputs={"dst": cut}, label="peel_cut")
    emit_blur(plan, cut, soft, 0.05 * p["size"], "peel_soft")
    plan.dispatch(PROFILE, params={**one, "curl": p["curl"]}, inputs={"id": unit, "cut": cut, "soft": soft, "own": own},
                  outputs={k: plan.output(k) for k in ("gone", "edge", "height", "piece")}, label="peel_profile")


@node(
    "peel_off", category="filter", version=1,
    inputs={}, optional_inputs={"height": Gray, "id": Id, "density": Gray},
    outputs={"gone": Gray, "edge": Gray, "height": Gray, "piece": Id}, default_output="gone",
    params={
        "amount": Float(0.0, 1.0, default=0.3, doc="share of the skin that has come off"),
        "size": Length(0.004, 0.5, default=0.05, doc="width of a typical flake; the patches they leave are up to several times as wide"),
        "rough": Float(0.0, 1.0, default=0.6, doc="how torn the edge is (0.2 = thick paint or enamel in clean flakes, 0.6 = old paint, plaster, 1 = crumbling brick)"),
        "edges": Float(0.0, 2.0, default=0.5, doc="with height: how much corners, edges and high spots lose their skin first (0 = anywhere)"),
        "curl": Float(0.0, 1.0, default=0.3, doc="how far the skin lifts at its edge (0 = plaster, brick, 1 = curling old paint)"),
        "stretch": Float(1.0, 12.0, default=1.0, doc="how much longer than wide the flakes are (4 = paint on wood, along the grain)"),
        "direction": Enum("x", "y", default="x", doc="the way long flakes run"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    passes=peel_passes, kernels=BLUR_KERNELS + HIST_KERNELS + (AWAY, FIELD, CUT, PROFILE),
    reference="patina.tex.reference.peel_off:peel_off",
    ranges={n: (0.0, 1.0) for n in ("gone", "edge", "height")},
    tests=TestSpec(reference_tol=1e-2, res_tol=0.03, res_tol_outputs={"gone": 0.038, "edge": 0.034},      # crumbs and an edge of one texel
                   skip=("roll",), skip_reason="the flakes are anchored to the tile, so rolling the height is not meant to roll them"),
    doc="A thin hard skin that comes off in torn flakes: paint, plaster, limewash, enamel, the fired skin of a brick, gilding, scale. Drive "
        "colour, height and roughness with the same mask, that is what makes it real: mix(skin_colour, body_colour, k.gone), "
        "h + 0.03 * k.height, rougher where it is gone. gone: 1 = off, with a crisp torn border. edge: a thin line on that border (paler or "
        "dirtier). height: the skin at 0.75, its lifted edge up to 1, the uneven body below 0.3. piece: a number per flake for tile_random (some spots "
        "fresh, some long weathered). Give it the finished height so that corners wear first, and the id of bricks, boards or panels so that each "
        "peels on its own. density: where the skin fails (damp spots, the lower wall): 1 = first, 0 = it holds. amount stays the share of the whole surface. Two of them with the same size and seed and a smaller amount below make paint, primer and wood.",
)
def peel_off(ctx, height, id, density, amount, size, rough, edges, curl, stretch, direction, seed): ...


peel_off.decl.atlas_note = "bake the wear per part instead: peel_off reads the neighbourhood across the whole tile"
