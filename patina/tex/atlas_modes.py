"""Atlas forms of the neighbourhood nodes (docs/internals.md, section 4.4).

In an atlas material (``wrap=False``) a filter must not read across UV islands or wrap around the
atlas. Each neighbourhood node gets an ``atlas(plan)`` function here that dispatches island-aware
kernels (``patina/tex/wgsl/atlas/``): taps count only on the centre texel's island and the sums are
divided by the weight of the kept taps (normalised convolution); samples that leave the island stop
a march or keep the texel's own value; distances never cross islands. Gutter texels (island 0)
pass their input through (they are filled at the end, ``atlas_fill``).

Nodes that only make sense on a tile (``mirror``, ``rotate90``, ``repeat``, ``offset``) and
``normal_from_height`` (it has no tangent frame; the material's normal uses the mesh's) are refused
in atlas materials with E303. Point nodes (levels, mix, arithmetic) run unchanged.

The wrap=True kernels and passes are untouched, so tiling materials render bit-identically.
``install(registry)`` runs once from ``get_registry()``, after every node module is imported.
"""

from __future__ import annotations

import math

from patina.core.registry import Gray, GrayOrColor, Like, Numeric, Vec2, kernel
from patina.tex.nodes._spatial import MORPH_SUB
from patina.tex.reference.ao import ao_table
from patina.tex.reference.blur import gaussian_weights
from patina.tex.reference.blurred import curvature_sigmas
from patina.tex.reference.directional_blur import dblur_table
from patina.tex.reference.jfa import jfa_steps

# Largest filter radius in texels the direct atlas kernels take; larger radii are clipped (W331).
MAX_RADIUS = 96
# Distance node: metres reported on an island with no seed.
NO_SEED_METRES = 1.0

A_BLUR = kernel("atlas_blur_axis", "atlas/blur_axis.wgsl", params=[("axis", "vec2<i32>"), ("radius", "i32")],
                inputs={"src": GrayOrColor}, outputs={"dst": Like("src")}, table="f32", neighbourhood=True)
A_MORPH = kernel("atlas_morph", "atlas/morph.wgsl", params=[("radius", "i32"), ("r2", "f32"), ("op", "u32")],
                 inputs={"src": GrayOrColor}, outputs={"dst": Like("src")}, neighbourhood=True)
A_JFA_INIT = kernel("atlas_jfa_init", "atlas/jfa_init.wgsl", params=[("mode", "u32")],
                    inputs={"mask": Gray}, outputs={"dst": Vec2}, neighbourhood=True)
A_FILL_INIT = kernel("atlas_fill_init", "atlas/fill_init.wgsl", outputs={"dst": Vec2}, neighbourhood=True)
A_JFA_STEP = kernel("atlas_jfa_step", "atlas/jfa_step.wgsl", params=[("step", "i32"), ("same_island", "u32")],
                    inputs={"src": Vec2}, outputs={"dst": Vec2}, neighbourhood=True)
A_JFA_DIST = kernel("atlas_jfa_distance", "atlas/jfa_distance.wgsl", params=[("none", "f32")],
                    inputs={"seeds": Vec2}, outputs={"out": Gray}, neighbourhood=True)
A_BEVEL = kernel("atlas_bevel_out", "atlas/bevel_out.wgsl", params=[("width", "f32"), ("profile", "u32")],
                 inputs={"seeds": Vec2}, outputs={"out": Gray}, neighbourhood=True)
A_GATHER = kernel("atlas_gather", "atlas/gather.wgsl", inputs={"x": Numeric, "seeds": Vec2},
                  outputs={"dst": Like("x")}, neighbourhood=True)
A_DBLUR = kernel("atlas_directional_blur", "atlas/directional_blur.wgsl", inputs={"x": GrayOrColor},
                 outputs={"out": Like("x")}, table="vec4<f32>", neighbourhood=True)
A_GRAD = kernel("atlas_slope_grad", "atlas/slope_grad.wgsl", inputs={"src": Gray}, outputs={"dst": Vec2},
                neighbourhood=True)
A_MARCH = kernel("atlas_slope_march", "atlas/slope_march.wgsl",
                 params=[("step", "f32"), ("samples", "i32"), ("mode", "u32")],
                 inputs={"x": GrayOrColor, "grad": Vec2}, outputs={"out": Like("x")}, neighbourhood=True)
A_SMEAR = kernel("atlas_smear", "atlas/smear.wgsl",
                 params=[("angle", "f32"), ("length", "f32"), ("falloff", "f32"), ("mode", "u32"),
                         ("has_length_by", "u32"), ("length_at", "u32")],
                 inputs={"x": GrayOrColor, "length_by": Gray}, outputs={"out": Like("x")}, neighbourhood=True)
A_WARP = kernel("atlas_warp", "atlas/warp.wgsl",
                params=[("amount", "f32"), ("freq", "i32"), ("octaves", "i32"), ("seed", "u32"),
                        ("has_by", "u32"), ("has_by_slope", "u32")],
                inputs={"x": GrayOrColor, "by": Vec2, "by_slope": Gray}, outputs={"out": Like("x")},
                neighbourhood=True)
A_AO = kernel("atlas_ao", "atlas/ao.wgsl", inputs={"height": Gray}, outputs={"out": Gray},
              table="vec4<f32>", neighbourhood=True)

FILL_KERNELS = (A_FILL_INIT, A_JFA_STEP, A_GATHER)
REFUSED = {
    "mirror": "it mirrors the tile, and an atlas has no tile; mirror the mesh part instead",
    "rotate90": "it turns the tile, and an atlas has no tile",
    "repeat": "it repeats the tile, and an atlas has no tile; use triplanar(...) for repeating detail",
    "offset": "it shifts the tile, and an atlas has no tile",
    "normal_from_height": "an atlas normal needs the mesh's tangent frame; the material's normal "
                          "channel (and below.normal) use it, so put the height into a layer instead",
}


# --------------------------------------------------------------------------- helpers


def _radius(plan, r: float, what: str) -> float:
    """Clip a radius in texels to MAX_RADIUS (W331) and report islands narrower than it (W330)."""
    r = float(r)
    if r > MAX_RADIUS:
        plan.warn("W331", f"{plan.decl.name}: the {what} of {r:.0f} texels is clipped to {MAX_RADIUS} texels "
                          "in an atlas material",
                  hint="use a shorter length (metres), or render at a smaller size",
                  data={"texels": round(r, 1), "max": MAX_RADIUS})
        r = float(MAX_RADIUS)
    a = plan.ctx.atlas
    if a is not None and r >= 2.0 and hasattr(a, "narrow_islands"):
        narrow = a.narrow_islands(r)
        if narrow:
            plan.warn("W330", f"{plan.decl.name}: {len(narrow)} of {a.n_islands} UV islands are narrower than "
                              f"the {what} ({r:.1f} texels, {r / plan.ctx.texel_density * 1000:.1f} mm); "
                              "there the filter only sees the narrow island",
                      hint="fine for bevel strips; for wide effects use 3D noise (fbm3d) or a smaller "
                           "length",
                      data={"islands": len(narrow), "of": a.n_islands, "texels": round(r, 2),
                            "first": [int(i) for i in narrow[:8]]})
    return r


def emit_atlas_blur(plan, src, dst, sigma: float, label="blur"):
    """Separable normalised Gaussian on the atlas, direct taps (no decimation: islands do not
    survive a downsample)."""
    sigma = _radius(plan, 3.0 * float(sigma), "blur radius") / 3.0
    w = gaussian_weights(sigma)
    r = (len(w) - 1) // 2
    tmp = plan.temp(src.type)
    plan.dispatch(A_BLUR, params={"axis": (1, 0), "radius": r}, inputs={"src": src}, outputs={"dst": tmp},
                  table=w, label=f"{label}_x")
    plan.dispatch(A_BLUR, params={"axis": (0, 1), "radius": r}, inputs={"src": tmp}, outputs={"dst": dst},
                  table=w, label=f"{label}_y")


def emit_atlas_morph(plan, src, dst, radius: float, op: str, label="morph"):
    r = _radius(plan, radius, "radius")
    plan.dispatch(A_MORPH, params={"radius": int(math.ceil(r)), "r2": r * r, "op": 1 if op == "max" else 0},
                  inputs={"src": src}, outputs={"dst": dst}, label=label)


def emit_atlas_jfa(plan, init_kernel, init_params, init_inputs, same_island: bool, label="jfa"):
    """Atlas jump flood (not wrapped); returns the Vec2 nearest-seed temp."""
    a, b = plan.temp(Vec2), plan.temp(Vec2)
    plan.dispatch(init_kernel, params=init_params, inputs=init_inputs, outputs={"dst": a}, label=f"{label}_init")
    for s in jfa_steps(max(plan.ctx.size)):
        plan.dispatch(A_JFA_STEP, params={"step": s, "same_island": 1 if same_island else 0},
                      inputs={"src": a}, outputs={"dst": b}, label=f"{label}_{s}")
        a, b = b, a
    return a


def emit_atlas_fill(plan, src, dst, label="fill"):
    """Gutter fill: every gutter texel takes the value of the nearest covered texel (any island)."""
    seeds = emit_atlas_jfa(plan, A_FILL_INIT, {}, {}, False, f"{label}_jfa")
    plan.dispatch(A_GATHER, inputs={"x": src, "seeds": seeds}, outputs={"dst": dst}, label=label)


# --------------------------------------------------------------------------- per node


def _blur(plan):
    emit_atlas_blur(plan, plan.input("x"), plan.output("out"), plan.params["sigma"])


def _sharpen(plan):
    from patina.tex.nodes.sharpen import SHARPEN_COMBINE

    x = plan.input("x")
    b = plan.temp(x.type)
    emit_atlas_blur(plan, x, b, plan.params["radius"], "sharpen_blur")
    plan.dispatch(SHARPEN_COMBINE, params={"amount": plan.params["amount"],
                                           "clamp_out": 1 if plan.params["clamp"] else 0},
                  inputs={"x": x, "b": b}, outputs={"dst": plan.output("out")}, label="sharpen")


def _cavity(plan):
    from patina.tex.nodes.cavity import CAVITY_COMBINE

    h = plan.input("height")
    b = plan.temp(Gray)
    emit_atlas_blur(plan, h, b, plan.params["radius"], "cavity_blur")
    plan.dispatch(CAVITY_COMBINE, params={"strength": plan.params["strength"]},
                  inputs={"h": h, "b": b}, outputs={"dst": plan.output("out")}, label="cavity")


def _curvature(plan):
    from patina.tex.nodes.curvature import CURV_COMBINE

    h = plan.input("height")
    bs = []
    for i, s in enumerate(curvature_sigmas(plan.params["radius"])):
        b = plan.temp(Gray)
        emit_atlas_blur(plan, h, b, s, f"curv_blur{i}")
        bs.append(b)
    plan.dispatch(CURV_COMBINE, params={"strength": plan.params["strength"]},
                  inputs={"h": h, "b0": bs[0], "b1": bs[1], "b2": bs[2]},
                  outputs={n: plan.output(n) for n in ("convex", "concave", "signed")}, label="curvature")


def _dilate(plan):
    emit_atlas_morph(plan, plan.input("x"), plan.output("out"), plan.params["radius"], "max", "dilate")


def _erode(plan):
    emit_atlas_morph(plan, plan.input("x"), plan.output("out"), plan.params["radius"], "min", "erode")


def _edge_detect(plan):
    x = plan.input("x")
    r = 0.5 * plan.params["width"]
    hi, lo = plan.temp(x.type), plan.temp(x.type)
    emit_atlas_morph(plan, x, hi, r, "max", "edge_dilate")
    emit_atlas_morph(plan, x, lo, r, "min", "edge_erode")
    plan.dispatch(MORPH_SUB, inputs={"a": hi, "b": lo}, outputs={"dst": plan.output("out")}, label="edge_sub")


def _distance(plan):
    mode = 1 if plan.params["target"] == "off" else 0
    seeds = emit_atlas_jfa(plan, A_JFA_INIT, {"mode": mode}, {"mask": plan.input("mask")}, True)
    plan.dispatch(A_JFA_DIST, params={"none": NO_SEED_METRES}, inputs={"seeds": seeds},
                  outputs={"out": plan.output("out")}, label="jfa_distance")


def _bevel(plan):
    from patina.tex.nodes.bevel import PROFILES

    w = _radius(plan, plan.params["width"], "bevel width")
    seeds = emit_atlas_jfa(plan, A_JFA_INIT, {"mode": 1}, {"mask": plan.input("mask")}, True, "bevel_jfa")
    plan.dispatch(A_BEVEL, params={"width": w, "profile": PROFILES.index(plan.params["profile"])},
                  inputs={"seeds": seeds}, outputs={"out": plan.output("out")}, label="bevel_out")


def _directional_blur(plan):
    L = _radius(plan, 0.5 * plan.params["length"], "half length") * 2.0
    plan.dispatch(A_DBLUR, inputs={"x": plan.input("x")}, outputs={"out": plan.output("out")},
                  table=dblur_table(plan.params["angle"], L), label="directional_blur")


def _slope_blur(plan):
    from patina.tex.nodes.slope_blur import MODES

    g = plan.temp(Vec2)
    plan.dispatch(A_GRAD, inputs={"src": plan.input("slope")}, outputs={"dst": g}, label="slope_grad")
    samples = int(plan.params["samples"])
    inten = plan.params["intensity"]
    _radius(plan, abs(inten), "smear length")
    plan.dispatch(A_MARCH, params={"step": inten / samples, "samples": samples,
                                   "mode": MODES.index(plan.params["mode"])},
                  inputs={"x": plan.input("x"), "grad": g}, outputs={"out": plan.output("out")},
                  label="slope_march")


def _smear(plan):
    L = _radius(plan, plan.params["length"], "tail length")
    lb = plan.input("length_by")
    from patina.core.registry import FieldHandle

    plan.dispatch(A_SMEAR, params={"angle": plan.params["angle"], "length": L,
                                   "falloff": plan.params["falloff"],
                                   "mode": ("max", "average").index(plan.params["mode"]),
                                   "has_length_by": 0 if lb is None else 1,
                                   "length_at": ("tail", "mark").index(plan.params.get("length_at", "mark"))},
                  inputs={"x": plan.input("x"), "length_by": lb if lb is not None else FieldHandle("dummy", "length_by", Gray, (1, 1))},
                  outputs={"out": plan.output("out")}, label="smear")


def _warp(plan):
    from patina.core.registry import FieldHandle

    by, bs = plan.input("by"), plan.input("by_slope")
    amt = _radius(plan, plan.params["amount"], "displacement")
    plan.dispatch(A_WARP, params={"amount": amt, "freq": int(plan.params["freq"]),
                                  "octaves": int(plan.params["octaves"]), "seed": int(plan.params["seed"]),
                                  "has_by": 0 if by is None else 1, "has_by_slope": 0 if bs is None else 1},
                  inputs={"x": plan.input("x"),
                          "by": by if by is not None else FieldHandle("dummy", "by", Vec2, (1, 1)),
                          "by_slope": bs if bs is not None else FieldHandle("dummy", "by_slope", Gray, (1, 1))},
                  outputs={"out": plan.output("out")}, label="warp")


def _ao(plan):
    r = _radius(plan, plan.params["radius"], "radius")
    plan.dispatch(A_AO, inputs={"height": plan.input("height")}, outputs={"out": plan.output("out")},
                  table=ao_table(r), label="ao")


ATLAS = {
    "blur": (_blur, (A_BLUR,)),
    "sharpen": (_sharpen, (A_BLUR,)),
    "cavity": (_cavity, (A_BLUR,)),
    "curvature": (_curvature, (A_BLUR,)),
    "dilate": (_dilate, (A_MORPH,)),
    "erode": (_erode, (A_MORPH,)),
    "edge_detect": (_edge_detect, (A_MORPH,)),
    "distance": (_distance, (A_JFA_INIT, A_JFA_STEP, A_JFA_DIST)),
    "bevel": (_bevel, (A_JFA_INIT, A_JFA_STEP, A_BEVEL)),
    "directional_blur": (_directional_blur, (A_DBLUR,)),
    "slope_blur": (_slope_blur, (A_GRAD, A_MARCH)),
    "smear": (_smear, (A_SMEAR,)),
    "warp": (_warp, (A_WARP,)),
    "ao": (_ao, (A_AO,)),
}


def install(registry) -> None:
    """Attach the atlas forms to the registry's declarations (once, idempotent)."""
    for name, (fn, kernels) in ATLAS.items():
        d = registry.lookup_internal(name)
        if d is None:   # a trimmed test registry
            continue
        d.atlas = fn
        d.atlas_kernels = tuple(kernels)
    for name, note in REFUSED.items():
        d = registry.lookup_internal(name)
        if d is not None:
            d.atlas_note = note
