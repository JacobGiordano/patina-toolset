"""Words of the layer stack that are not nodes: the height modes of ``layer(height=...)`` and
``mask_of`` / ``alpha_of``. ``patina describe`` and the MCP ``describe_node`` tool show these
entries, so ``describe height_max`` answers like ``describe levels`` does. ``add`` is both a math
node and a height mode; describe shows both.

The parameter list (names, ranges, defaults) comes from ``patina.lang.sig.HEIGHT_MODES``, the same
table the compiler checks calls against; only the prose lives here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from patina.lang.sig import HEIGHT_MODES, fmt_default

# What "level" and the other height numbers are measured in; shown under every height mode.
HEIGHT_UNITS = (
    "Height numbers (level, scale, thickness, depth, range, softness) are raw stack height units: "
    "the same numbers as the surface heights you feed in (tiles.height or fbm give 0..1), after the "
    "layers below have added or carved theirs. They are not the final 0..1 height map and not "
    "fractions of the tile; material(relief=) sets how tall one unit is. The sheet readout prints "
    "the raw range ('raw 0.13..1.35'); `patina stats FILE layer:NAME.height` gives the raw height "
    "after a layer (base.height before any layer)."
)


@dataclass
class Keyword:
    name: str
    kind: str                 # "height mode" or "layer reference"
    call: str
    summary: str
    formula: str = ""
    params: dict = field(default_factory=dict)   # name -> plain-language meaning
    example: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


_LEVEL = "base height of the layer's own surface, in raw stack height units (see units below)"
_SCALE = "how much of the layer surface's height p is added to level (Hc = level + scale * p)"
_FOLLOW = ("0 = level is a fixed height; above 0 = level counts from the surface below, softened over this radius (fraction "
           "of the tile width): the layer drapes over the shapes, level=0 lies level with them, 0.05 lies 0.05 on top")
_COVERS = ("share of the picture the layer hides, 0 = nothing; left out = level alone decides. The level is worked out from the heights, and level then only adds to it "
           "(a mask on top hides less)")
_RAGGED = ("noise at the border, for the unevenness of the surface below: 0 = none, 0.3 = natural (what covers takes by itself), 1 = torn")
_FILLET = ("how far the layer banks up where it meets something higher (height units): thin at the edge instead of a hard "
           "line. 0 = off; 0.02-0.1 for mortar, mud, snow, moss")
_SOFT = "width of the edge in height units: 0 = hard edge, larger = the layer fades in over that height difference"

KEYWORDS: dict[str, Keyword] = {k.name: k for k in [
    Keyword("add", "height mode", "add(thickness=1)",
            "Deposits material on top: paint, dust, moss, snow crust. The height rises by thickness "
            "times the layer surface's height p (1 if the surface sets no height) where the mask is.",
            "new height = H + m * thickness * p",
            {"thickness": "how much height is added where the mask is 1 (raw height units)"},
            ('paint = surface(albedo="#2f5d3a", roughness=0.45)',
             'layer("paint", paint, mask=coat, height=add(thickness=0.05))')),
    Keyword("subtract", "height mode", "subtract(depth=1)",
            "Carves into whatever is there: pits, scratches, grooves, rust pitting. The height drops by "
            "depth times the layer surface's height p where the mask is.",
            "new height = H - m * depth * p",
            {"depth": "how much height is removed where the mask is 1 (raw height units)"},
            ('grooves = surface(height=scratches(count=40, seed=4), roughness=0.6)',
             'layer("scratches", grooves, mask=1, height=subtract(depth=0.2))')),
    Keyword("height_max", "height mode", "height_max(level=0, scale=1, softness=0, follow=0, fillet=0, covers=0, ragged=0)",
            "Two surfaces, and the higher one shows: the first choice for anything that lies on or in a surface "
            "(mortar, sand between cobbles, water in dips, mud, snow, moss). The layer shows only where its own height "
            "Hc = level + scale * p is above the height below. Do not guess the level: covers=0.3 finds the one that hides 30 % of the picture. With "
            "follow the level counts from the softened surface below, so it covers sunk pieces and leaves high ones "
            "clear; with fillet it banks up at the contact. Leave the mask out: the heights decide where it is.",
            "Hc = level + scale * p (+ softened H with follow);  alpha = m where Hc > H (soft over softness);  "
            "new height = H + alpha * (Hc - H)",
            {"level": _LEVEL, "scale": _SCALE, "softness": _SOFT, "follow": _FOLLOW, "fillet": _FILLET, "covers": _COVERS, "ragged": _RAGGED},
            ('mortar = surface(albedo="#857d72", roughness=0.9, height=0.1 * fbm(freq=40, octaves=5))',
             'layer("mortar", mortar, height=height_max(level=-0.1, follow=0.03, fillet=0.06))',
             'sand = surface(albedo="#a08a66", roughness=0.9, height=fbm(freq=8, seed=5).levels(0.3, 0.7))',
             'layer("sand", sand, height=height_max(covers=0.3, scale=0.1, level=0.1 * fbm(freq=3)))'),
            ("level, scale (and thickness, depth of add and subtract) take a map as well as a number: more in a corner, less on a path, "
             "or painted strokes: layout(parts=\"...\", units=100).mask.blur(0.03). With covers the map says where and covers how much.",
             "Water is flat: covers=0.2, scale=0, ragged=0.")),
    Keyword("height_min", "height mode", "height_min(level=0, scale=1, softness=0, covers=0, ragged=0)",
            "The mirror image of height_max: the layer shows only where Hc is below the height below, "
            "and pushes the height down to Hc there. Presses or stamps a shape in (footprints, tyre "
            "tracks, a flattened path).",
            "Hc = level + scale * p;  alpha = m where Hc < H;  new height = H + alpha * (Hc - H)",
            {"level": _LEVEL, "scale": _SCALE, "softness": _SOFT, "covers": _COVERS, "ragged": _RAGGED},
            ('track = surface(height=1 - tyre_print, roughness=0.7)',
             'layer("track", track, mask=lane, height=height_min(level=0.2, scale=0.3))')),
    Keyword("height_blend", "height mode", "height_blend(level=0, scale=1, range=1, softness=0.1, follow=0, covers=0, ragged=0)",
            "Turns a soft mask into an edge that follows the heights: at mask 0.5 the higher of the two "
            "heights wins; towards mask 1 the layer wins even where it is up to range lower, towards 0 "
            "it loses even where it is up to range higher. Moss or snow creeping over stones, puddles "
            "with a height-following shore.",
            "Hc = level + scale * p;  alpha from (Hc - H) shifted by (m - 0.5) * 2 * range, soft over softness;  "
            "new height = H + alpha * (Hc - H)",
            {"level": _LEVEL, "scale": _SCALE,
             "range": "how far (in height units) the mask can push the comparison either way",
             "softness": _SOFT, "follow": _FOLLOW, "covers": _COVERS + "; counted at mask 0.5", "ragged": _RAGGED},
            ('moss = surface(albedo="#4a5a2a", roughness=0.85, height=fbm(freq=16, seed=6))',
             'layer("moss", moss, mask=damp, height=height_blend(level=0.3, scale=0.2, range=0.5))'),
            ("Mask 0 and 1 are exact; opacity scales the result but does not shift the comparison.",)),
    Keyword("replace", "height mode", "replace(level=0, scale=1, follow=0)",
            "A plain blend to the height Hc by the mask, with no comparison. Also for flat things "
            "resting on rough ground: give the surface the ground's blurred height plus its own.",
            "Hc = level + scale * p;  new height = H + m * (Hc - H)",
            {"level": _LEVEL, "scale": _SCALE, "follow": _FOLLOW},
            ('leaf = surface(albedo="#6b4a22", height=below.height.blur(0.008) + 0.5 * leaves.height)',
             'layer("leaves", leaf, mask=leaves.height.threshold(0.01), height=replace(level=0, scale=1))')),
    Keyword("keep", "height mode", "keep()",
            "The default: the layer changes colour, roughness and metallic only, never the height. Use it "
            "when the height of the material does not depend on the layer (stains, discolouration).",
            "new height = H", {},
            ('stain = surface(albedo="#8a7a60")',
             'layer("stain", stain, mask=blotches, height=keep(), blend_albedo="multiply")')),
    Keyword("mask_of", "layer reference", 'mask_of("name")',
            "Inside a later layer: the mask m of an earlier layer (its mask input, clamped to 0..1, times "
            "its opacity), before any height comparison.",
            "", {},
            ('rust_mask = (1 - mask_of("paint")).blur(0.008)',
             'layer("rust", rust, mask=rust_mask, height=subtract(depth=0.1))'),
            ("Works only inside a later layer and only for an earlier one (E208 otherwise).",)),
    Keyword("alpha_of", "layer reference", 'alpha_of("name")',
            "Inside a later layer: where an earlier layer really shows (its final coverage alpha, after "
            "the height comparison of height_max, height_min and height_blend).",
            "", {},
            ('wet_rim = alpha_of("snow").blur(0.01) - alpha_of("snow")',
             'layer("slush", slush, mask=wet_rim.levels(0, 0.3))'),
            ("Works only inside a later layer and only for an earlier one (E208 otherwise).",)),
]}


def _range(p) -> str:
    return f"{fmt_default(p.lo)} to {fmt_default(p.hi)}" if p.lo is not None and p.hi is not None else ""


def keyword_text(name: str) -> str:
    k = KEYWORDS[name]
    if k.kind == "height mode":
        head = f"{k.call}  (height mode: layer(..., height={k.name}(...)))"
    else:
        head = f"{k.call}  (layer reference, inside a later layer's mask or surface)"
    out = [head, f"  {k.summary}"]
    if k.formula:
        out.append(f"  {k.formula}")
        out.append("  H = height below, p = the layer surface's height (1 if unset), m = mask x opacity")
    sigs = {p.name: p for p in HEIGHT_MODES.get(name, [])} if k.kind == "height mode" else {}
    if sigs:
        out.append("  params:")
        w = max(len(n) for n in sigs)
        for n, p in sigs.items():
            out.append(f"    {n:<{w}}  Float {_range(p)}, default {fmt_default(p.default)}  ({k.params.get(n, '')})")
    if k.example:
        out.append("  example:")
        out += [f"    {line}" for line in k.example]
    for n in k.notes:
        out.append(f"  {n}")
    if k.kind == "height mode" and name != "keep":
        out.append(f"  units: {HEIGHT_UNITS}")
    return "\n".join(out)


def keyword_json(name: str) -> dict:
    k = KEYWORDS[name]
    d = {"name": k.name, "kind": k.kind.replace(" ", "_"), "signature": k.call, "doc": k.summary,
         "formula": k.formula, "example": "\n".join(k.example), "notes": list(k.notes)}
    if k.kind == "height mode":
        d["params"] = [{"name": p.name, "type": "Float", "default": p.default, "min": p.lo, "max": p.hi,
                        "doc": k.params.get(p.name, "")} for p in HEIGHT_MODES[name]]
        if name != "keep":
            d["units"] = HEIGHT_UNITS
    return d
