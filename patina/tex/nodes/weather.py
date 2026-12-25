"""weather: dirt, rain runs and wear for any surface, read from its height. Reference and full description:
patina/tex/reference/weather.py."""

import math

from patina.core.registry import (Color, Enum, FieldHandle, Float, Gray, Id, Length, Seed, TestSpec, kernel, node)
from patina.tex.nodes._histogram import KERNELS as HIST_KERNELS, histogram_levels
from patina.tex.nodes._spatial import BLUR_KERNELS, emit_blur
from patina.tex.reference.weather import cuts, fall_steps, run_cells

GEO = kernel("weather_geo", "filter/weather_geo.wgsl", params=[("step", "i32")],
             inputs={"height": Gray, "b1": Gray, "b2": Gray}, outputs={"dst": Color}, neighbourhood=True)
PICK = kernel("weather_pick", "filter/weather_pick.wgsl", params=[("channel", "u32")],
              inputs={"src": Color}, outputs={"dst": Gray})
FIELD = kernel("weather_field", "filter/weather_field.wgsl",
               params=[("seed", "u32"), ("f_run", "i32"), ("length", "f32"), ("step", "i32")],
               inputs={"geo": Color, "lv": Color, "b1": Gray, "mid": Color}, outputs={"dst": Color}, neighbourhood=True)
FALL = kernel("weather_fall", "filter/weather_fall.wgsl", params=[("step", "i32")],
              inputs={"src": Color}, outputs={"dst": Color}, neighbourhood=True)
MIX = kernel("weather_mix", "filter/weather_mix.wgsl",
             params=[("seed", "u32"), ("has_id", "u32"), ("settle", "f32"), ("sway", "f32"), ("f_run", "i32"), ("step", "i32")],
             inputs={"geo": Color, "lv": Color, "b1": Gray, "mid": Color, "fall": Color, "id": Id}, outputs={"dst": Color}, neighbourhood=True)
CUT = kernel("weather_cut", "filter/weather_cut.wgsl", params=[("amount", "f32"), ("wear", "f32")],
             inputs={"src": Color, "gl": Color, "wl": Color},
             outputs={"grime": Gray, "runs": Gray, "worn": Gray, "drift": Gray})


def _quantiles(plan, src, channel, lo, hi):
    one = plan.temp(Gray)
    plan.dispatch(PICK, params={"channel": channel}, inputs={"src": src}, outputs={"dst": one}, label="weather_pick")
    return histogram_levels(plan, one, lo, hi)


def weather_passes(plan):
    p = plan.params
    w = plan.ctx.size[0]
    h = plan.input("height")
    ident = plan.input("id")
    b1, b2, geo = plan.temp(Gray), plan.temp(Gray), plan.temp(Color)
    emit_blur(plan, h, b1, 0.35 * p["scale"], "weather_b1")
    emit_blur(plan, h, b2, 1.6 * p["scale"], "weather_b2")
    step = max(int(math.floor(0.6 * p["scale"] + 0.5)), 1)
    plan.dispatch(GEO, params={"step": step},
                  inputs={"height": h, "b1": b1, "b2": b2}, outputs={"dst": geo}, label="weather_geo")
    lv = _quantiles(plan, geo, 3, 0.7, 0.98)
    mid = histogram_levels(plan, h, 0.5, 0.5)
    a, b = plan.temp(Color), plan.temp(Color)
    plan.dispatch(FIELD, params={"seed": p["seed"], "f_run": run_cells(p["run_width"], w), "length": p["run_length"], "step": step},
                  inputs={"geo": geo, "lv": lv, "b1": b1, "mid": mid}, outputs={"dst": a}, label="weather_field")
    if p["gravity"] == "down":
        for jump in fall_steps(p["run_length"]):
            plan.dispatch(FALL, params={"step": jump}, inputs={"src": a}, outputs={"dst": b}, label="weather_fall")
            a, b = b, a
    f = plan.temp(Color)
    plan.dispatch(MIX, params={"seed": p["seed"], "has_id": int(ident is not None), "settle": p["settle"],
                               "sway": 5.0 * p["run_width"], "f_run": run_cells(p["run_width"], w), "step": step},
                  inputs={"geo": geo, "lv": lv, "b1": b1, "mid": mid, "fall": a, "id": ident or FieldHandle("dummy", "id", Id, (1, 1))},
                  outputs={"dst": f}, label="weather_mix")
    gl = _quantiles(plan, f, 0, *cuts(p["amount"]))
    wl = _quantiles(plan, f, 1, *cuts(0.3 * p["wear"]))
    plan.dispatch(CUT, params={"amount": p["amount"], "wear": p["wear"]}, inputs={"src": f, "gl": gl, "wl": wl},
                  outputs={n: plan.output(n) for n in ("grime", "runs", "worn", "drift")}, label="weather_cut")


@node(
    "weather", category="filter", version=5,
    inputs={"height": Gray}, optional_inputs={"id": Id},
    outputs={"grime": Gray, "runs": Gray, "worn": Gray, "drift": Gray}, default_output="grime",
    params={
        "amount": Float(0.0, 1.0, default=0.35, doc="share of the surface under grime (0.2 = kept clean, 0.5 = never washed)"),
        "wear": Float(0.0, 1.0, default=0.4, doc="how much of the edges and high spots is rubbed bare (1 = about 30 % of the surface)"),
        "settle": Float(0.0, 2.0, default=1.0,
                        doc="how much the grime keeps to joints, pits and low ground (0 = patches anywhere, 2 = hollows only)"),
        "scale": Length(0.002, 0.05, default=0.008, doc="size of the hollows and edges that count: about the width of a joint"),
        "run_length": Length(0.01, 0.8, default=0.15, doc="how far rain carries dirt down from ledges and overhangs: most runs are about this long, a few twice as long"),
        "run_width": Length(0.001, 0.03, default=0.004, doc="width of one run"),
        "gravity": Enum("down", "none", default="down", doc="down: a wall, image top is up; none: a floor, no runs"),
        "seed": Seed(),
    },
    tileable=True, res_stable=True, neighbourhood=True,
    passes=weather_passes, kernels=BLUR_KERNELS + HIST_KERNELS + (GEO, PICK, FIELD, FALL, MIX, CUT),
    reference="patina.tex.reference.weather:weather",
    ranges={n: (0.0, 1.0) for n in ("grime", "runs", "worn", "drift")},
    tests=TestSpec(
        reference_tol=1e-2, res_tol=0.03,
        skip=("roll",),
        skip_reason="patches and runs are anchored to the tile, so rolling the height is not meant to roll them; "
                    "tests/test_wear_kit.py checks the seam"),
    doc="Ages any surface from its height: give it the finished height (m.height, planks, tiles, scan(..).height, base.height) "
        "and lay its masks over the clean material. grime: soot and dirt in torn patches that cross joints and units, thicker "
        "in hollows, thinner on high spots; with id some units take more than others. runs: rain streaks and a broad stain below ledges, sills "
        "and overhangs (not on the back of deep openings). worn: edges and high spots rubbed bare, broken up. drift: slow change over the wall, 0..1, for "
        "sun-bleached and damp areas (albedo * (0.8 + 0.4 * w.drift)). The height's units do not matter. Three layers do "
        "most of the work: grime (a dark colour, blend_albedo=\"multiply\"), runs (the same, weaker) and worn (paler, fresh "
        "material). For floors gravity=\"none\".",
)
def weather(ctx, height, id, amount, wear, settle, scale, run_length, run_width, gravity, seed): ...


weather.decl.atlas_note = "bake the wear per part instead: weather reads the neighbourhood across the whole tile"
