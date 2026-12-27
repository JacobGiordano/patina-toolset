"""Node signatures as the language sees them.

`Sig` is one normalised shape for (a) registry declarations (`patina.core.registry.NodeDecl`, owned by
the core) and (b) nodes the language must know before the registry has them: the arithmetic nodes
internals 1.2 names and the material constructs. A language-level `Sig` is
"pending": the compiler checks calls against it, and validation reports E212 until the registry provides
a node of that name, whose version then takes over.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field, replace
from typing import Any

FIELD_TYPES = ("Gray", "Color", "Vec2", "Vec3", "Id")
BUNDLE_TYPES = ("Surface", "Stack")


def type_name(t: Any) -> str:
    """Name of a field/param type, whether the registry uses classes, instances or strings.

    A union input type (``GrayOrColor``) becomes its members joined by ``|`` ("Gray|Color");
    an output ``Like("x")`` stays "Like(x)" (resolved per call, see ``like_inputs``)."""
    if t is None:
        return "Any"
    members = getattr(t, "members", None)
    if members:
        return "|".join(type_name(m) for m in members)
    if isinstance(t, str):
        return str.__str__(t)
    n = getattr(t, "type", None)
    if isinstance(n, str) and n:
        return n
    n = getattr(t, "__name__", None)
    if isinstance(n, str):
        return n
    return type(t).__name__


def type_members(t: str) -> list[str]:
    """The field types an input type string accepts ("Gray|Color" -> ["Gray", "Color"])."""
    return t.split("|")


def like_inputs(t: str) -> list[str] | None:
    """Input names of an output type "Like(a, b)", or None for a concrete type."""
    if t.startswith("Like(") and t.endswith(")"):
        return [x.strip() for x in t[5:-1].split(",") if x.strip()]
    return None


def like_type(types: list[str]) -> str | None:
    """Type of a Like(...) output for these input types: Gray broadcasts to any other type;
    two different non-Gray types do not combine (None). Mirrors registry.widest."""
    if any(t == "Any" for t in types):
        rest = [t for t in types if t != "Any"]
        return like_type(rest) if rest else "Any"
    other = {t for t in types if t != "Gray"}
    if not other:
        return "Gray"
    return other.pop() if len(other) == 1 else None


def pretty_type(t: str) -> str:
    """Plain words for a type string: "Gray or Color", "same type as x"."""
    li = like_inputs(t)
    if li is not None:
        return "same type as " + (li[0] if len(li) == 1 else
                                  " / ".join(li) + " (Gray widens to the other type)")
    return " or ".join(type_members(t))


@dataclass
class ParamSig:
    name: str
    kind: str  # Float, Int, Bool, Enum, Seed, Vec2Param, IntVec2Param, Vec3Param, ColorParam, Length, or other
    default: Any = None
    lo: Any = None
    hi: Any = None
    choices: tuple[str, ...] | None = None
    doc: str = ""
    required: bool = False
    min_len: int | None = None  # list kinds (Points, ColorStops): allowed number of items
    max_len: int | None = None


@dataclass
class Sig:
    name: str
    category: str = ""
    version: int = 1
    inputs: list[tuple[str, str]] = field(default_factory=list)
    optional_inputs: list[tuple[str, str]] = field(default_factory=list)
    params: list[ParamSig] = field(default_factory=list)
    outputs: dict[str, str] = field(default_factory=lambda: {"out": "Gray"})
    default_output: str = "out"
    doc: str = ""
    tileable: bool | None = None
    res_stable: bool | None = None
    available: bool = True  # False: the language knows it, the registry does not (E212)
    call: str = ""   # shown signature when the call shape is not inputs + params (material constructs)

    @property
    def all_inputs(self) -> list[tuple[str, str]]:
        return self.inputs + self.optional_inputs

    def param(self, name: str) -> ParamSig | None:
        for p in self.params:
            if p.name == name:
                return p
        return None

    @property
    def positional_order(self) -> list[str]:
        return [n for n, _ in self.all_inputs] + [p.name for p in self.params]

    def signature(self) -> str:
        if self.call:
            return self.call
        parts = [n for n, _ in self.inputs]
        parts += [f"{n}=None" for n, _ in self.optional_inputs]
        for p in self.params:
            parts.append(p.name if p.required else f"{p.name}={fmt_default(p.default)}")
        return f"{self.name}({', '.join(parts)})"


def fmt_default(v: Any) -> str:
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, float):
        return format(v, "g")
    if isinstance(v, str):
        return f'"{v}"'
    if isinstance(v, (list, tuple)):
        if not v:
            return "[]"
        if v and all(isinstance(x, (list, tuple)) for x in v):   # a list of pairs: [(0, 0), (1, 1)]
            return "[" + ", ".join(fmt_default(x) for x in v) + "]"
        return "(" + ", ".join(fmt_default(x) for x in v) + ")"
    return repr(v)


# --------------------------------------------------------------------------- registry adapter


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    for n in names:
        if isinstance(obj, dict) and n in obj:
            return obj[n]
        if not isinstance(obj, dict) and hasattr(obj, n):
            return getattr(obj, n)
    return default


def _ordered_items(x: Any) -> list[tuple[str, Any]]:
    if x is None:
        return []
    if isinstance(x, dict):
        return list(x.items())
    out = []
    for item in x:
        if isinstance(item, tuple) and len(item) == 2:
            out.append(item)
        else:
            out.append((_get(item, "name"), item))
    return out


def _param_from_decl(name: str, p: Any) -> ParamSig:
    kind = type_name(_get(p, "type", default=p))
    choices = _get(p, "choices", default=None)
    return ParamSig(
        name=name or _get(p, "name"),
        kind=kind,
        default=_get(p, "default"),
        lo=_get(p, "min", "lo"),
        hi=_get(p, "max", "hi"),
        choices=tuple(choices) if choices is not None else None,
        doc=_get(p, "doc", default="") or "",
        required=bool(_get(p, "required", default=False)),
        min_len=_get(p, "min_len"),
        max_len=_get(p, "max_len"),
    )


def sig_from_decl(decl: Any) -> Sig:
    outputs = {n: type_name(t) for n, t in _ordered_items(_get(decl, "outputs"))} or {"out": "Gray"}
    return Sig(
        name=_get(decl, "name"),
        category=_get(decl, "category", default="") or "",
        version=int(_get(decl, "version", default=1)),
        inputs=[(n, type_name(t)) for n, t in _ordered_items(_get(decl, "inputs"))],
        optional_inputs=[(n, type_name(t)) for n, t in _ordered_items(_get(decl, "optional_inputs"))],
        params=[_param_from_decl(n, p) for n, p in _ordered_items(_get(decl, "params"))],
        outputs=outputs,
        default_output=_get(decl, "default_output", default=None) or next(iter(outputs)),
        doc=_get(decl, "doc", default="") or "",
        tileable=_get(decl, "tileable"),
        res_stable=_get(decl, "res_stable"),
    )


# --------------------------------------------------------------------------- language-level nodes

ARITH_NODES = ("add", "sub", "mul", "div", "neg", "min", "max")
STACK_CHANNELS = {
    "height": "Gray", "albedo": "Color", "roughness": "Gray", "metallic": "Gray", "emissive": "Color",
    "opacity": "Gray", "normal": "Vec3", "curvature": "Gray", "ao": "Gray",
}
SURFACE_CHANNELS = {"albedo": "Color", "roughness": "Gray", "metallic": "Gray", "height": "Gray",
                    "emissive": "Color", "opacity": "Gray", "detail": "Vec2"}
MATERIAL_CHANNELS = {"albedo": "Color", "roughness": "Gray", "metallic": "Gray", "height": "Gray",
                     "normal": "Vec3", "ao": "Gray", "emissive": "Color", "opacity": "Gray"}

# layer(blend_albedo=...): "normal" puts the layer's albedo over the stack; "multiply" puts
# below * layer albedo (stains, tints). Same tuple as patina/tex/reference/stack.py BLEND_MODES.
BLEND_MODES = ("normal", "multiply")

# Height modes of layer(height=...).
# Bounds in height units; the stack_height node (patina/tex/nodes/stack_internal.py) uses the same.
AMOUNT_MAX = 100.0   # thickness, depth, range, softness: 0..AMOUNT_MAX
LEVEL_MAX = 100.0    # level, scale: -LEVEL_MAX..LEVEL_MAX
HEIGHT_RANGE_MAX = LEVEL_MAX * AMOUNT_MAX   # material(height_range=(lo, hi)): -max..max
TILE_SIZE_RANGE = (0.001, 1000.0)           # material(tile_size=metres): 1 mm to 1 km


def _amount(name, default):
    return ParamSig(name, "Float", default, 0.0, AMOUNT_MAX)


def _level(name, default):
    return ParamSig(name, "Float", default, -LEVEL_MAX, LEVEL_MAX)


FOLLOW_MAX = 0.12                                 # follow: a radius, fraction of the tile width
RAGGED_MAX = 4.0                                  # ragged: noise at the border, for the unevenness of the surface below
RAGGED_WITH_COVERS = 0.3                          # what covers=... takes when ragged is not given
OPTIONAL_HEIGHT = ("follow", "fillet", "covers", "ragged")     # height-mode parameters that stay out of the IR at 0 (off)


def _follow():
    return ParamSig("follow", "Float", 0.0, 0.0, FOLLOW_MAX)


def _settle():
    return [ParamSig("covers", "Float", 0.0, 0.0, 1.0), ParamSig("ragged", "Float", 0.0, 0.0, RAGGED_MAX)]


FIELD_HEIGHT = {"level": "height_level", "scale": "height_scale", "thickness": "height_scale", "depth": "height_scale"}   # may be a map

HEIGHT_MODES: dict[str, list[ParamSig]] = {
    "add": [_amount("thickness", 1.0)],
    "subtract": [_amount("depth", 1.0)],
    "height_max": [_level("level", 0.0), _level("scale", 1.0), _amount("softness", 0.0), _follow(),
                   _amount("fillet", 0.0), *_settle()],
    "height_min": [_level("level", 0.0), _level("scale", 1.0), _amount("softness", 0.0), *_settle()],
    "height_blend": [_level("level", 0.0), _level("scale", 1.0), _amount("range", 1.0),
                     _amount("softness", 0.1), _follow(), *_settle()],
    "replace": [_level("level", 0.0), _level("scale", 1.0), _follow()],
    "keep": [],
}


def _pending() -> dict[str, Sig]:
    s: dict[str, Sig] = {}
    num = "Gray|Color|Vec2|Vec3"
    for n in ("add", "sub", "mul", "div", "min", "max"):
        s[n] = Sig(n, "math", inputs=[("a", num), ("b", num)], outputs={"out": "Like(a, b)"},
                   doc=f"Arithmetic node behind the recipe operators and {n}(a, b).")
    s["neg"] = Sig("neg", "math", inputs=[("a", num)], outputs={"out": "Like(a)"}, doc="Unary minus.")
    s["const_gray"] = Sig("const_gray", "math", params=[ParamSig("value", "Float", 0.0)],
                          outputs={"out": "Gray"}, doc="A number used where a Gray field is expected.")
    s["const_color"] = Sig("const_color", "math", params=[ParamSig("value", "ColorParam", (0.0, 0.0, 0.0))],
                           outputs={"out": "Color"}, doc="A colour used where a Color field is expected (linear RGB).")
    s["surface"] = Sig("surface", "stack", optional_inputs=list(SURFACE_CHANNELS.items()),
                       outputs={"out": "Surface"},
                       doc="A bundle of material channels; channels left out are not touched by a layer.")
    s["layer"] = Sig("layer", "stack",
                     inputs=[("surface", "Surface")], optional_inputs=[("mask", "Gray")],
                     params=[ParamSig("opacity", "Float", 1.0, 0.0, 1.0),
                             ParamSig("blend_albedo", "Enum", "normal", choices=BLEND_MODES,
                                      doc='"normal": the layer\'s albedo; "multiply": below.albedo times '
                                          "the layer's albedo (stains, tints)"),
                             ParamSig("small", "Bool", False,
                                      doc="the layer is meant to cover little (nails, cracks): W210 only "
                                          "when it covers nothing at all")],
                     outputs={"stack": "Stack", "mask": "Gray", "alpha": "Gray"}, default_output="stack",
                     call='layer(name, surface, mask=1, height=keep(), opacity=1, blend_albedo="normal", small=False)',
                     doc='layer(name, surface, mask=1, height=keep(), opacity=1, blend_albedo="normal", small=False): '
                         "one entry of material(layers=[...]). small=True marks a layer that is meant to cover "
                         "little (nails, cracks, rust spots): no W210 unless it covers nothing at all.")
    s["material"] = Sig("material", "stack", inputs=[("base", "Surface")],
                        params=[ParamSig("relief", "Float", 0.01, 0.0, 0.5,
                                         doc="one height unit as a fraction of the tile width"),
                                ParamSig("wrap", "Bool", True),
                                ParamSig("ao_radius", "Float", 0.05, 0.005, 0.25,
                                         doc="how far ao looks for occluders, fraction of the tile width")],
                        outputs=dict(MATERIAL_CHANNELS), default_output="albedo",
                        call="material(base, layers=[], relief=0.01, wrap=True, ao_radius=0.05, height_range=None, "
                             "tile_size=None, tile=\"xy\")",
                        doc="material(base, layers=[...], relief=0.01, wrap=True, ao_radius=0.05, height_range=None, "
                            "tile_size=None, tile=\"xy\"): the final material. height_range=(lo, hi) fixes the height "
                            "normalisation (raw height units; lo maps to 0, hi to 1, outside is clipped with W231), "
                            "so several materials share one displacement scale; without it the height's own range is "
                            "used. tile_size=2.0 says the tile is 2 m across: readouts then give texels and stroke "
                            "widths in millimetres (`patina units` converts sizes); it changes no value; "
                            "tile_size=(2.0, 2.5) for a square texture mapped to 2 m across x 2.5 m down (lengths "
                            "down are fractions of the height; the normals and ao then follow the real shape). tile=\"x\" makes a "
                            "strip that repeats across but not down (a wall from floor to ceiling, a trim): filters, "
                            "normals and ao clamp at the top and bottom edge instead of wrapping, so effects tied to "
                            "an edge (rising damp, streaks from the top) stay at that edge; generators stay periodic.")
    s["below"] = Sig("below", "stack", inputs=[("stack", "Stack")],
                     params=[ParamSig("channel", "Enum", "height", choices=tuple(STACK_CHANNELS))],
                     outputs={"out": "Any"}, doc="Reads one channel of the stack under the current layer.",
                     call="below.<channel> (height, albedo, roughness, metallic, emissive, opacity, normal, curvature, ao)")
    s["scan"] = Sig("scan", "scan",
                    params=[ParamSig("name", "Str", None, required=True,
                                     doc="folder name of a set under the scan root ($PATINA_SCAN_ROOT, "
                                         "--scan-root; default reference/quixel)"),
                            ParamSig("repeat", "IntVec2Param", None, 1, 64,
                                     doc="whole copies across the tile, n or (x, y); default: the smallest "
                                         "that keeps the scan's aspect ((1, 1) for a square set)"),
                            ParamSig("tile", "Float", None, 0.001, 1000.0,
                                     doc="the tile's width in metres instead of repeat; must hold the scan a "
                                         "whole number of times"),
                            ParamSig("rotate", "Enum", 0, choices=("0", "90", "180", "270"),
                                     doc="clockwise quarter turns in degrees; the normal turns with it"),
                            ParamSig("offset", "Vec2Param", (0.0, 0.0), -1.0, 1.0,
                                     doc="moves the scan by tile fractions (+x right, +y down), wrapped"),
                            ParamSig("unit", "Enum", "cm", choices=("mm", "cm", "m"),
                                     doc="what one height unit is; the height is 0 at the scan's lowest "
                                         "point and .depth at its highest"),
                            ParamSig("normal_y", "Enum", "gl", choices=("gl", "dx"),
                                     doc="green direction of the set's normal map: gl (up; Megascans, "
                                         "measured on every imported set) or dx (down)")],
                    outputs={"out": "Surface", "albedo": "Color", "roughness": "Gray", "metallic": "Gray",
                             "height": "Gray", "detail": "Vec2", "normal": "Vec3", "normal_x": "Gray",
                             "normal_y": "Gray", "normal_z": "Gray", "ao": "Gray"},
                    default_output="out",
                    call='scan(name, repeat=None, tile=None, rotate=0, offset=(0, 0), unit="cm", normal_y="gl")',
                    doc='scan(name, repeat=None, tile=None, rotate=0, offset=(0, 0), unit="cm", normal_y="gl"): '
                        "a scanned surface set as a Surface (albedo, roughness, metallic 0, height in "
                        "`unit`, detail) for material(base=...) or layer(...). Fields to build masks: "
                        ".height (units), .albedo, .roughness, .ao, .normal (Vec3, DirectX), .normal_x / "
                        ".normal_y / .normal_z (Gray; on a wall -normal_y faces up), .detail. Numbers: "
                        ".relief (the material relief for real-size normals), .tile (metres the tile "
                        "covers), .depth (the scan's height range in units). Licensed scan data: renders "
                        "that use it stay out of the repository.")
    return s


PENDING: dict[str, Sig] = _pending()
# Language-level names: a recipe cannot assign to them.
LANGUAGE_NAMES = frozenset({"below", "mask_of", "alpha_of", "material", "layer", "surface", "min", "max", "use"})
# Nodes whose structure the language owns even once the registry has them (only the version comes
# from the registry): arithmetic is polymorphic, the stack constructs are compiled specially.
LANGUAGE_OWNED = frozenset(ARITH_NODES) | {"surface", "layer", "material", "below", "scan"}


def merged_sig(name: str, registry: Any) -> Sig | None:
    """The signature the compiler checks a call against, or None if nothing knows the name."""
    decl = registry.lookup(name) if registry is not None else None
    pending = PENDING.get(name)
    if pending is not None and (name in LANGUAGE_OWNED or decl is None):
        sig = replace(pending)
        sig.available = decl is not None
        if decl is not None:
            sig.version = int(_get(decl, "version", default=1))
            sig.doc = _get(decl, "doc", default="") or sig.doc
        return sig
    if decl is None:
        return None
    return sig_from_decl(decl)


# --------------------------------------------------------------------------- did-you-mean

_SYNONYMS = {"low": "lo", "high": "hi", "minimum": "lo", "maximum": "hi", "frequency": "freq",
             "colour": "color", "size": "scale"}


# Unknown node names that mean an effect another node makes (E201): name -> (nodes, plain hint).
# Checked before the spelling match, which would offer e.g. 'subtract' for 'streaks'.
_RUNS = ("seep", "smear")
_RUNS_HINT = ("runs and streaks from a source are seep(src, angle=90) (fingers that fade and end crisp, "
              "a tide line) or smear(src, angle=90) (a soft fading tail); angle 90 runs down, -90 up")
_MARKS = ("points", "scatter")
_MARKS_HINT = ("marks at chosen spots are points([(x, y), ...], size=...); many random ones are "
               "scatter(count=...)")
NODE_CONCEPTS: dict[str, tuple[tuple[str, ...], str]] = {
    "bricks": (("bricks", "masonry", "tiles"), "brick walls are bricks(count=(8, 24)), from a photo: patina start bricks PHOTO; blocks and field stones masonry(count=(8, 20), wear=0.45); "
               "a plain grid with every other row shifted is tiles(count=(4, 8), row_offset=0.5)"),
    **{w: (_RUNS, _RUNS_HINT) for w in (
        "streak", "streaks", "run", "runs", "drip", "drips", "dribble", "dribbles", "rundown",
        "run_off", "runoff", "leak", "leaks", "trickle", "trickles", "rain_streaks", "water_streaks",
        "rust_runs", "stain_runs", "drag")},
    **{w: (_MARKS, _MARKS_HINT) for w in (
        "spots", "spot", "marks", "mark", "dots", "dot", "holes", "hole", "stamp", "stamps", "place",
        "positions", "point", "pins", "studs")},
    "cos": (("sin",), "cos(x) is sin(x + 1.5708) (radians)"),
    "tan": (("sin",), "there is no tan; sin(x) / sin(x + 1.5708) where it does not reach 0"),
    "floor": (("fract",), "floor(x) is x - fract(x)"),
    "ceil": (("fract",), "ceil(x) is x - fract(x) + 1 except on whole numbers; usually x - fract(x) does"),
    "round": (("fract",), "round(x) is (x + 0.5) - fract(x + 0.5)"),
    "frac": (("fract",), "the part after the decimal point is fract(x)"),
    "fmod": (("mod",), "floor modulo is mod(x, by)"),
    "modulo": (("mod",), "floor modulo is mod(x, by)"),
    "sqrt": (("pow",), "the square root is pow(x, 0.5) (0 for x <= 0)"),
    "cell": (("pick_cells",), "one cell of a grid: grid.cell(column, row) on a tiles/planks result "
             "(g = tiles(...); g.cell(4, 9)); several: g.pick(cells=[...]) or g.pick(count=3, seed=2)"),
    "pick": (("pick_cells",), "chosen cells of a grid: g.pick(cells=[(4, 9)]) or g.pick(count=3, seed=2) "
             "on a tiles/planks result g"),
}


def concept_hint(name: str) -> tuple[list[str], str] | None:
    """(suggested nodes, hint) for an unknown node name that names an effect (E201)."""
    hit = NODE_CONCEPTS.get(name.lower())
    return (list(hit[0]), hit[1]) if hit else None


def suggest(name: str, candidates: list[str], n: int = 3) -> list[str]:
    """Close matches: difflib first, then a token heuristic ('low' -> 'in_lo')."""
    cands = list(dict.fromkeys(c for c in candidates if c))
    out = difflib.get_close_matches(name, cands, n=n, cutoff=0.6)
    if out:
        return out
    key = _SYNONYMS.get(name, name)
    hits = []
    for c in cands:
        toks = c.split("_")
        if key in toks or any(len(t) >= 2 and len(key) >= 2 and (key.startswith(t) or t.startswith(key))
                              for t in toks):
            hits.append(c)
    if hits:
        return hits[:n]
    return difflib.get_close_matches(name, cands, n=n, cutoff=0.45)
