"""Layer stack expansion (docs/internals.md, section 10).

The IR keeps the material constructs as bundle nodes (internals 1.2): ``surface`` (channels as
optional inputs), ``layer`` (inputs ``below``, ``surface``, ``mask``; params ``name``, ``height``,
``opacity``), ``below`` (input ``stack``, param ``channel``) and ``material`` (input ``stack``;
params ``relief``, ``wrap``, ``ao_radius``). ``expand`` rewrites such a document into one of field
nodes only, which the evaluator then runs like any other:

- a stack is a dict channel -> field reference (height, albedo, roughness, metallic, emissive,
  opacity). The base surface fills the channels it leaves out with constants (``DEFAULTS``).
- each layer becomes one ``stack_height`` node (new height, alpha, mask) and one ``stack_mix``
  node per colour channel its surface sets; ``nL.mask`` / ``nL.alpha`` point at ``stack_height``.
- ``below`` becomes a plain reference to the stack's channel, or for ``normal``, ``ao`` and
  ``curvature`` the matching nodes on that stack's height (made once per stack).
- ``material`` becomes the finalize nodes: ``stack_hnorm`` (normalised height and its range),
  ``normal_from_height`` (DirectX) + ``stack_decode_normal``, ``ao``.
- statistics: per layer a ``stack_stats`` reduction of (mask, alpha, visible alpha), where the
  visible alpha is alpha times (1 - alpha) of every later layer that overwrites everything it writes.

Synthetic node ids are ``<bundle node id>:<part>`` (``n12:h``), so diagnostics can name the
recipe's node; ``map_node`` does that.

Atlas materials (``wrap=False``; the runner is ``patina.tex.atlas``): heights are
metres and ``relief`` does not apply; the normal is ``atlas_normal`` on the mesh's tangent frame
(the uploads ``mesh:frame_t``, ``mesh:frame_b``, ``mesh:normal_ws``); ``ao`` is the island-aware
height AO times the mesh's baked AO (``mesh:ao``) when it exists; every material channel is
gutter-filled (``atlas_fill``; the height before it is normalised, so its range is the islands'
range); the layer statistics count covered texels only (masks times ``mesh:coverage``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from patina.lang.sig import BLEND_MODES, HEIGHT_MODES, MATERIAL_CHANNELS, OPTIONAL_HEIGHT, SURFACE_CHANNELS

BUNDLES = ("surface", "layer", "below", "material")
STATE_CHANNELS = ("height", "albedo", "roughness", "metallic", "emissive", "opacity")
COLOUR_CHANNELS = STATE_CHANNELS[1:]
DERIVED = ("normal", "ao", "curvature")
# Values of channels nothing sets (albedo is linear 0.5).
DEFAULTS = {"height": 0.0, "albedo": (0.5, 0.5, 0.5), "roughness": 0.5, "metallic": 0.0,
            "emissive": (0.0, 0.0, 0.0), "opacity": 1.0}
# Modes whose coverage replaces the height under it (alpha = 1 gives H' = Hc).
LERP_MODES = frozenset({"height_max", "height_min", "height_blend", "replace"})
MATERIAL_DEFAULTS = {"relief": 0.01, "wrap": True, "ao_radius": 0.05}
# the same bounds as the language signature of material(...) (patina/lang/sig.py)
from patina.lang.sig import HEIGHT_RANGE_MAX  # noqa: E402  (stack_hrange's lo/hi bound)
MATERIAL_RANGES = {"relief": (0.0, 0.5), "ao_radius": (0.005, 0.25)}
# Statistics thresholds (fractions of the tile).
NEARLY_EMPTY = 0.005
NEARLY_EMPTY_ATLAS = 0.0005   # atlas materials: share of the covered texels
# W212 only when most of the layer is really overwritten: visible at most this share of its coverage
HIDDEN_VISIBLE = 0.4
FLAT_HEIGHT = 1e-6


class StackError(Exception):
    def __init__(self, code, message, node=None, hint=None, data=None):
        super().__init__(message)
        self.code, self.message, self.node, self.hint, self.data = code, message, node, hint, data


def map_node(nid):
    """A synthetic node id (``n12:h``) -> the IR node it came from (``n12``)."""
    return str(nid).split(":", 1)[0] if nid is not None else None


_PART_NAMES = {"hn": "height_norm", "nrm": "normal", "nrm_enc": "normal_enc", "curv": "curvature"}


def timing_label(nid, doc: dict) -> str | None:
    """A readable name for an expanded node id, for per-node timings: ``n63:ao`` ->
    ``material:ao``, ``n31:h`` -> ``layer:rust:height_blend`` (a layer's height step is named by
    its mode), ``n31:albedo`` -> ``layer:rust:albedo``, ``n4:def_albedo`` -> ``surface:base:default_albedo``.
    None for an id that is not an expanded one (``n12``)."""
    owner, sep, part = str(nid).partition(":")
    if not sep:
        return None
    rec = next((r for r in doc.get("nodes", []) if r.get("id") == owner), None)
    typ = (rec or {}).get("type")
    params = (rec or {}).get("params") or {}
    if typ == "layer":
        head = f"layer:{params.get('name', owner)}"
        if part == "h":
            h = params.get("height")
            part = h.get("mode", "keep") if isinstance(h, dict) else "height"
    elif typ == "surface":
        names = [k for k, v in (doc.get("names") or {}).items() if str(v).partition(".")[0] == owner]
        head = f"surface:{names[0] if names else owner}"
    elif typ in ("material", "below"):
        head = typ
    else:
        head = owner
    if part.startswith("def_"):
        part = "default_" + part[4:]
    elif part.startswith("vis") and part[3:].isdigit():
        part = "visible_under_" + part[3:]
    return f"{head}:{_PART_NAMES.get(part, part)}"


@dataclass
class LayerInfo:
    name: str
    index: int
    node: str
    mode: str
    channels: list            # what the layer writes, in STATE_CHANNELS order
    mask: str                 # field references in the expanded document
    alpha: str
    state: dict               # the stack after this layer
    stats: str | None = None  # the stack_stats output (1 x 1)
    below: str = ""           # the IR id the stack under this layer comes from (layer or surface)
    small: bool = False       # layer(..., small=True): meant to cover little, no W210 unless empty
    off: bool = False         # covers=0 written out (a knob at zero): meant to show nothing, no W210
    top: str | None = None    # stack_stats of where this layer is the uppermost one showing


@dataclass
class Expanded:
    doc: dict
    layers: list = field(default_factory=list)       # the material's chain, base to top (statistics)
    all_layers: list = field(default_factory=list)   # every layer record, chain or not (layer:<name>)
    material: dict | None = None     # {"node", "relief", "wrap", "ao_radius", "range"}
    base: dict | None = None         # the stack before any layer
    final: dict | None = None
    height_set: bool = False         # the base or some layer defines height
    # (ref, field type, surface id, channel): surface channels the evaluator type-checks once the
    # flat document is typed (an IR surface could hand a Color to roughness)
    channel_types: list = field(default_factory=list)
    synthetic: set = field(default_factory=set)   # ids of the nodes the expansion emitted
    base_top: str | None = None   # stack_stats of where no layer covers the base
    _ref_map: dict = field(default_factory=dict)
    _derive: Callable | None = None

    @property
    def is_material(self) -> bool:
        return self.material is not None

    def map_ref(self, ref: str) -> str:
        return self._ref_map.get(ref, ref)

    def resolve(self, name: str) -> str:
        """A requested output name -> a field reference in ``doc``.

        Material channels, ``names`` entries, IR references (``n12.alpha``), and the stack
        names ``layer:<name>.<part>`` (part: ``mask``, ``alpha``, a stack channel or
        ``normal``/``ao``/``curvature`` of the stack after that layer) and ``base.<channel>``.
        Unknown names pass through unchanged (the evaluator reports them)."""
        doc = self.doc
        if name in doc.get("outputs", {}):
            return doc["outputs"][name]
        if name.startswith("layer:"):
            # a part never contains a dot; the layer name might (IR documents)
            lname, _, part = name[6:].rpartition(".")
            by_name = {L.name: L for L in self.all_layers}
            if lname not in by_name:
                raise StackError("E201", f"no layer named '{lname}'",
                                 hint="layers: " + ", ".join(by_name) if by_name else "the material has no layers",
                                 data={"name": name})
            L = by_name[lname]
            if part in ("mask", "alpha"):
                return getattr(L, part)
            return self._channel(L.state, part, name)
        if name.startswith("base.") and self.base is not None:
            return self._channel(self.base, name[5:], name)
        if name in doc.get("names", {}):
            return doc["names"][name]
        return self.map_ref(name)

    def _channel(self, state, part, name):
        if part in STATE_CHANNELS:
            return state[part]
        if part in DERIVED:
            return self._derive(state, part)
        if part == "detail" and "detail" in state:   # a scan's normal detail (Vec2)
            return state["detail"]
        raise StackError("E211", f"'{name}': no part '{part}'",
                         hint="parts: mask, alpha, " + ", ".join(STATE_CHANNELS + DERIVED),
                         data={"name": name})

    def internal_refs(self) -> dict:
        """Fields the material statistics need: the height range and one record per layer."""
        out = {}
        if self.material is not None:
            out["range"] = self.material["range"]
            for L in self.layers:
                out[f"stats:{L.index}"] = L.stats
                if L.top is not None:
                    out[f"top:{L.index}"] = L.top
            if self.base_top is not None:
                out["top:base"] = self.base_top
        return out


def _norm(ref: str, default_outputs: dict) -> str:
    nid, dot, out = str(ref).partition(".")
    if not dot and nid in default_outputs:
        return f"{nid}.{default_outputs[nid]}"
    return str(ref)


def expand(doc: dict, lookup: Callable) -> Expanded:
    """Rewrite bundle nodes into field nodes. ``lookup(type)`` gives a declaration (for versions)."""
    records = doc.get("nodes", [])
    if not any(r.get("type") in BUNDLES for r in records):
        return Expanded(doc=doc)

    default_out = {r["id"]: {"surface": "out", "layer": "stack", "below": "out", "material": "albedo"}
                   .get(r.get("type")) for r in records if r.get("type") in BUNDLES}
    mats = [r for r in records if r.get("type") == "material"]
    if len(mats) > 1:
        raise StackError("E216", "the document has more than one material node", node=mats[1]["id"])
    mparams = dict(MATERIAL_DEFAULTS)
    fixed_range = None
    if mats:
        mparams.update({k: v for k, v in (mats[0].get("params") or {}).items() if k in MATERIAL_DEFAULTS})
        if "height_range" in (mats[0].get("params") or {}):
            fixed_range = _height_range(mats[0]["params"]["height_range"], mats[0]["id"])
        unknown = set(mats[0].get("params") or {}) - set(MATERIAL_DEFAULTS) - {"height_range", "tile_size", "tile"}
        tm = (mats[0].get("params") or {}).get("tile", "xy")
        if tm not in ("xy", "x", "none"):
            raise StackError("E205", f'material: tile {tm!r} is not "xy", "x" or "none"', node=mats[0]["id"],
                             hint='tile="x" makes a strip that repeats across only, tile="none" an atlas; leave it out to tile both ways')
        ts = (mats[0].get("params") or {}).get("tile_size")
        tss = ts if isinstance(ts, (list, tuple)) and len(ts) == 2 else [ts]
        if ts is not None and any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.001 <= v <= 1000
                                  for v in tss):
            raise StackError("E205", f"material: tile_size {ts!r} is not a size (or an (across, down) pair) from "
                                     f"0.001 to 1000 metres", node=mats[0]["id"])
        if ts is not None and not 0.01 <= tss[-1] / tss[0] <= 100:
            raise StackError("E205", f"material: tile_size {ts!r} is more than 100 times as long one way as the other",
                             node=mats[0]["id"], hint="make a shorter piece and repeat it")
        if unknown:
            raise StackError("E216", f"material: unknown parameter(s) {sorted(unknown)}", node=mats[0]["id"])
        for k in ("relief", "ao_radius"):
            v = mparams[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise StackError("E205", f"material: {k} {v!r} is not a number", node=mats[0]["id"])
            lo, hi = MATERIAL_RANGES[k]
            if not lo <= v <= hi:      # also refuses NaN
                raise StackError("E205", f"material: {k} {v!r} is outside [{lo}, {hi}]",
                                 node=mats[0]["id"], data={"param": k, "value": v, "min": lo, "max": hi})
            mparams[k] = float(v)
        if mparams["wrap"] is not True and mparams["wrap"] is not False:
            raise StackError("E205", f"material: wrap {mparams['wrap']!r} is not True or False",
                             node=mats[0]["id"])
    atlas = mparams["wrap"] is False
    # a tile that is not square: slopes down it are less steep, and ao looks as far down as across (only written when needed)
    square = atlas or not mats or not isinstance(ts, (list, tuple)) or ts[0] == ts[1]
    aspect = {} if square else {"aspect": float(ts[1]) / float(ts[0])}
    feeds_avail = set(doc.get("atlas_feeds") or ())
    if atlas:
        need = {f"mesh:{m}" for m in ("frame_t", "frame_b", "normal_ws", "coverage")}
        if mats and not need <= feeds_avail:
            raise StackError("E302", "material: wrap=False (an atlas material) needs the mesh's atlas maps",
                             node=mats[0]["id"],
                             hint="atlas materials come from asset recipes: render the .asset file "
                                  "(patina render FILE.asset); in a .pat leave wrap out; tile=\"none\" keeps the borders of an atlas apart")
    do_fill = atlas and doc.get("atlas_fill", True) is not False

    out: list[dict] = []
    ref_map: dict[str, str] = {}
    surfaces: dict[str, dict] = {}
    states: dict[str, dict] = {}
    exp = Expanded(doc={}, _ref_map=ref_map)

    def emit(nid, typ, params, inputs):
        exp.synthetic.add(nid)
        d = lookup(typ)
        out.append({"id": nid, "type": typ, "version": d.version if d is not None else 1,
                    "params": params, "inputs": {k: v for k, v in inputs.items() if v is not None}})
        return nid

    def mapref(r):
        r = _norm(r, default_out)
        return ref_map.get(r, r)

    def state_of(ref, owner):
        r = _norm(ref, default_out)
        if r in states:
            return states[r]
        nid = r.partition(".")[0]
        if nid not in surfaces:
            raise StackError("E216", f"{owner}: {ref!r} is not a surface or a layer stack", node=owner)
        surf = surfaces[nid]
        st = {"_owner": nid}
        for ch in STATE_CHANNELS:
            if ch in surf:
                st[ch] = surf[ch]
            else:
                v = DEFAULTS[ch]
                if isinstance(v, tuple):
                    st[ch] = emit(f"{nid}:def_{ch}", "const_color", {"value": list(v)}, {}) + ".out"
                else:
                    st[ch] = emit(f"{nid}:def_{ch}", "const_gray", {"value": float(v)}, {}) + ".out"
        if "detail" in surf:
            st["detail"] = surf["detail"]   # a scan's normal detail (only stacks that have one carry it)
        if "height" in surf:
            exp.height_set = True
        states[r] = st
        return st

    def derive(state, part, owner=None):
        """normal / ao / curvature of a stack's height, emitted once per state. ``owner`` names the
        nodes (the material passes its own id, so its finalize nodes report under it)."""
        key = "_" + part
        if key in state:
            return state[key]
        owner = owner or state["_owner"]
        h = state["height"]
        if atlas and part == "normal":
            state[key] = emit(f"{owner}:nrm", "atlas_normal", {},
                              {"height": h, "frame_t": "mesh:frame_t.out", "frame_b": "mesh:frame_b.out",
                               "normal_ws": "mesh:normal_ws.out"}) + ".out"
        elif atlas and part == "ao":
            a = emit(f"{owner}:ao", "ao", {"relief": mparams["relief"], "radius": mparams["ao_radius"]},
                     {"height": h}) + ".out"
            if "mesh:ao" in feeds_avail:
                a = emit(f"{owner}:ao_mesh", "mul", {}, {"a": a, "b": "mesh:ao.out"}) + ".out"
            state[key] = a
        elif part == "normal" and "detail" in state:
            state[key] = emit(f"{owner}:nrm", "stack_detail_normal", {"relief": mparams["relief"], **aspect},
                              {"height": h, "detail": state["detail"]}) + ".out"
        elif part == "normal":
            enc = emit(f"{owner}:nrm_enc", "normal_from_height",
                       {"relief": mparams["relief"], "convention": "dx", **aspect}, {"height": h})
            state[key] = emit(f"{owner}:nrm", "stack_decode_normal", {}, {"enc": enc + ".out"}) + ".out"
        elif part == "ao":
            state[key] = emit(f"{owner}:ao", "ao", {"relief": mparams["relief"], "radius": mparams["ao_radius"], **aspect},
                              {"height": h}) + ".out"
        else:  # curvature
            state[key] = emit(f"{owner}:curv", "curvature", {}, {"height": h}) + ".signed"
        return state[key]

    exp._derive = derive
    layer_names: set[str] = set()
    by_id = {rec["id"]: rec for rec in records}

    def is_zero(ref) -> bool:
        """a mask times a written 0: a knob of the recipe that is turned off"""
        rec = by_id.get(str(ref).partition(".")[0], {})
        if rec.get("type") == "const_gray":
            return rec["params"].get("value") == 0
        return rec.get("type") == "mul" and any(is_zero(r) for r in rec["inputs"].values())

    for rec in records:
        nid, typ = rec["id"], rec.get("type")
        ins = rec.get("inputs") or {}
        params = rec.get("params") or {}
        if typ == "surface":
            bad = set(ins) - set(SURFACE_CHANNELS)
            if bad:
                raise StackError("E216", f"surface: unknown channel(s) {sorted(bad)}", node=nid,
                                 hint="channels: " + ", ".join(SURFACE_CHANNELS))
            surfaces[nid] = {ch: mapref(r) for ch, r in ins.items()}
            exp.channel_types += [(ref, SURFACE_CHANNELS[ch], nid, ch) for ch, ref in surfaces[nid].items()]
        elif typ == "layer":
            for k in ("below", "surface"):
                if k not in ins:
                    raise StackError("E216", f"layer: input {k!r} is not connected", node=nid)
            name = params.get("name")
            if not isinstance(name, str) or not name:
                raise StackError("E216", "layer: params.name must be a non-empty string", node=nid)
            if name in layer_names:
                raise StackError("E208", f"two layers are named '{name}'", node=nid,
                                 hint="give every layer its own name")
            layer_names.add(name)
            below = state_of(ins["below"], nid)
            snid = _norm(ins["surface"], default_out).partition(".")[0]
            if snid not in surfaces:
                raise StackError("E216", f"layer '{name}': input surface {ins['surface']!r} is not a surface",
                                 node=nid)
            surf = surfaces[snid]
            hp = _height_params(params.get("height", {"mode": "keep"}), nid, name)
            opacity = params.get("opacity", 1.0)
            if isinstance(opacity, bool) or not isinstance(opacity, (int, float)):
                raise StackError("E205", f"layer '{name}': opacity {opacity!r} is not a number", node=nid)
            hp["opacity"] = float(opacity)
            small = params.get("small", False)
            if not isinstance(small, bool):
                raise StackError("E205", f"layer '{name}': small {small!r} is not True or False", node=nid)
            blend_albedo = params.get("blend_albedo", "normal")
            if blend_albedo not in BLEND_MODES:
                raise StackError("E205", f"layer '{name}': blend_albedo {blend_albedo!r} is not one of "
                                         f"{list(BLEND_MODES)}", node=nid)
            mask = mapref(ins["mask"]) if "mask" in ins else None
            guide, profile = None, surf.get("height")
            covers, ragged = hp.pop("covers"), hp.pop("ragged")
            off = 0 < covers < 1e-5 or "mask" in ins and by_id.get(ins["mask"].partition(".")[0], {}).get("type") == "mul" and is_zero(ins["mask"])        # what the language makes of a written covers=0
            if (r := hp.pop("follow")) > 0:
                # the softened surface below, held up by its high spots: narrow gaps do not pull it down
                b = emit(f"{nid}:soft1", "blur", {"sigma": r}, {"x": below["height"]}) + ".out"
                b = emit(f"{nid}:soft2", "max", {}, {"a": below["height"], "b": b}) + ".out"
                guide = emit(f"{nid}:soft", "blur", {"sigma": r}, {"x": b}) + ".out"
            if "height_level" in ins:                   # level from a map
                lift = mapref(ins["height_level"])
                guide = lift if guide is None else emit(f"{nid}:lift", "add", {}, {"a": guide, "b": lift}) + ".out"
            if "height_scale" in ins:                   # scale, thickness or depth from a map
                gain = mapref(ins["height_scale"])
                profile = gain if profile is None else emit(f"{nid}:gain", "mul", {}, {"a": profile, "b": gain}) + ".out"
            if covers > 0 or ragged > 0:
                noise = emit(f"{nid}:ragged", "fbm", {"freq": 12, "octaves": 7, "gain": 0.6, "seed": 101 + 7 * len(exp.all_layers)}, {}) + ".out"
                guide = emit(f"{nid}:settle", "stack_settle",
                             {"scale": hp["scale"], "share": 1.0 - covers if hp["mode"] == "height_min" else covers, "find": covers > 0, "ragged": ragged},
                             {"below": below["height"], "noise": noise,
                              "profile": profile or emit(f"{nid}:one", "const_gray", {"value": 1.0}, {}) + ".out",
                              "guide": guide or emit(f"{nid}:zero", "const_gray", {"value": 0.0}, {}) + ".out"}) + ".out"
            h = emit(f"{nid}:h", "stack_height", hp,
                     {"below": below["height"], "mask": mask, "profile": profile, "guide": guide})
            st = dict(below)
            st = {k: v for k, v in st.items() if not k.startswith("_")}
            st["_owner"] = nid
            writes = []
            if hp["mode"] != "keep":
                st["height"] = f"{h}.height"
                writes.append("height")
                exp.height_set = True
            for ch in COLOUR_CHANNELS:
                if ch in surf:
                    mode = blend_albedo if ch == "albedo" else "normal"
                    st[ch] = emit(f"{nid}:{ch}", "stack_mix", {"weight": 1.0, "mode": mode},
                                  {"below": below[ch], "top": surf[ch], "alpha": f"{h}.alpha"}) + ".out"
                    writes.append(ch)
            # the scan normal detail (internals 10.2): a layer whose surface carries detail blends
            # it in by alpha; a layer that changes the height without detail wipes it by alpha
            bd, td = below.get("detail"), surf.get("detail")
            alpha = f"{h}.alpha"
            if td is not None and bd is not None:
                dd = emit(f"{nid}:detail_d", "sub", {}, {"a": td, "b": bd}) + ".out"
                dd = emit(f"{nid}:detail_m", "mul", {}, {"a": dd, "b": alpha}) + ".out"
                st["detail"] = emit(f"{nid}:detail", "add", {}, {"a": bd, "b": dd}) + ".out"
            elif td is not None:
                st["detail"] = emit(f"{nid}:detail", "mul", {}, {"a": td, "b": alpha}) + ".out"
            elif bd is not None and hp["mode"] != "keep":
                one = emit(f"{nid}:detail_one", "const_gray", {"value": 1.0}, {}) + ".out"
                keep = emit(f"{nid}:detail_keep", "sub", {}, {"a": one, "b": alpha}) + ".out"
                st["detail"] = emit(f"{nid}:detail", "mul", {}, {"a": bd, "b": keep}) + ".out"
            states[f"{nid}.stack"] = st
            ref_map[f"{nid}.mask"] = f"{h}.mask"
            ref_map[f"{nid}.alpha"] = f"{h}.alpha"
            exp.all_layers.append(LayerInfo(name, len(exp.all_layers), nid, hp["mode"],
                                            [c for c in STATE_CHANNELS if c in writes],
                                            f"{h}.mask", f"{h}.alpha", st, below=below["_owner"],
                                            small=small, off=off))
        elif typ == "below":
            if "stack" not in ins:
                raise StackError("E216", "below: input 'stack' is not connected", node=nid)
            ch = params.get("channel", "height")
            st = state_of(ins["stack"], nid)
            if ch in STATE_CHANNELS:
                ref_map[f"{nid}.out"] = st[ch]
            elif ch in DERIVED:
                ref_map[f"{nid}.out"] = derive(st, ch)
            else:
                raise StackError("E216", f"below: unknown channel {ch!r}", node=nid,
                                 hint="channels: " + ", ".join(STATE_CHANNELS + DERIVED))
        elif typ == "material":
            src = ins.get("stack") or ins.get("base")
            if src is None:
                raise StackError("E216", "material: input 'stack' is not connected", node=nid)
            fin = state_of(src, nid)
            if exp.base is None:
                exp.base = fin
            h_fin = fin["height"]
            if do_fill:
                # the gutter takes island values first, so the range is the islands' range
                h_fin = emit(f"{nid}:fill_height", "atlas_fill", {}, {"x": h_fin}) + ".out"
            hn = emit(f"{nid}:hn", "stack_hnorm", {}, {"h": h_fin})
            chans = {ch: fin[ch] for ch in COLOUR_CHANNELS}
            chans["height"] = f"{hn}.out"
            if fixed_range is not None:
                # the measured range (hn.range) still feeds the statistics and W231
                hr = emit(f"{nid}:hr", "stack_hrange", {"lo": fixed_range[0], "hi": fixed_range[1]},
                          {"h": h_fin})
                chans["height"] = f"{hr}.out"
            chans["normal"] = derive(fin, "normal", owner=nid)
            chans["ao"] = derive(fin, "ao", owner=nid)
            if do_fill:
                for ch in COLOUR_CHANNELS + ("normal", "ao"):
                    chans[ch] = emit(f"{nid}:fill_{ch}", "atlas_fill", {}, {"x": chans[ch]}) + ".out"
            for ch in MATERIAL_CHANNELS:
                ref_map[f"{nid}.{ch}"] = chans[ch]
            exp.final = fin
            exp.material = {"node": nid, "relief": mparams["relief"], "wrap": bool(mparams["wrap"]),
                            "ao_radius": mparams["ao_radius"], "range": f"{hn}.range",
                            "fixed_range": fixed_range, "atlas": atlas,
                            "fill": do_fill, "detail": "detail" in fin and not atlas,
                            "tile_size": (rec.get("params") or {}).get("tile_size"),
                            "tile": (rec.get("params") or {}).get("tile", "xy")}
        else:
            r2 = dict(rec)
            r2["inputs"] = {k: mapref(v) for k, v in ins.items()}
            out.append(r2)

    # the material's chain: walk down from its stack through each layer's below;
    # layers off the chain (possible in IR, not in recipes) get no statistics and hide nothing
    by_node = {L.node: L for L in exp.all_layers}
    if exp.final is not None:
        chain, cur = [], exp.final["_owner"]
        while cur in by_node and by_node[cur] not in chain:
            chain.append(by_node[cur])
            cur = by_node[cur].below
        exp.layers = chain[::-1]
    else:
        exp.layers = list(exp.all_layers)
    for i, L in enumerate(exp.layers):
        L.index = i
    if exp.layers:
        exp.base = states.get(f"{exp.layers[0].below}.stack") or state_of(exp.layers[0].below, exp.layers[0].node)

    # per-layer statistics (lazy: they run only when the evaluator asks for them)
    for i, L in enumerate(exp.layers):
        writes = set(L.channels)
        vis = L.alpha
        if writes:
            for j in range(i + 1, len(exp.layers)):
                M = exp.layers[j]
                covers = set(M.channels) - {"height"}
                if M.mode in LERP_MODES:
                    covers.add("height")
                if writes <= covers:
                    vis = emit(f"{L.node}:vis{j}", "stack_occlude", {}, {"a": vis, "b": M.alpha}) + ".out"
        ins = {"mask": L.mask, "alpha": L.alpha, "visible": vis}
        if atlas:   # statistics over covered texels only
            ins = {k: emit(f"{L.node}:cov_{k}", "mul", {}, {"a": v, "b": "mesh:coverage.out"}) + ".out"
                   for k, v in ins.items()}
        L.stats = emit(f"{L.node}:stats", "stack_stats", {}, ins) + ".stats"

    # "on top": where each layer is the uppermost one with any coverage, whatever channels it writes:
    # alpha_i * prod_{j > i} (1 - alpha_j); the base gets prod_j (1 - alpha_j). The shares of the
    # base and every layer add up to 100 %. Built top-down, so it costs two nodes per layer.
    if exp.layers and exp.material is not None:
        rest = None
        for L in reversed(exp.layers):
            top = L.alpha if rest is None else emit(f"{L.node}:top", "mul", {}, {"a": L.alpha, "b": rest}) + ".out"
            if rest is None:
                one = emit(f"{exp.material['node']}:one", "const_gray", {"value": 1.0}, {}) + ".out"
                rest = one
            rest = emit(f"{L.node}:under", "stack_occlude", {}, {"a": rest, "b": L.alpha}) + ".out"
            L.top = emit(f"{L.node}:topstats", "stack_stats", {},
                         {"mask": top, "alpha": top, "visible": top}) + ".stats"
        exp.base_top = emit(f"{exp.material['node']}:basetop", "stack_stats", {},
                            {"mask": rest, "alpha": rest, "visible": rest}) + ".stats"

    flat = {k: v for k, v in doc.items() if k not in ("nodes", "outputs", "names")}
    flat["nodes"] = out
    flat["outputs"] = {k: mapref(v) for k, v in doc.get("outputs", {}).items()}
    names = {}
    for k, v in doc.get("names", {}).items():
        r = mapref(v)
        if r.partition(".")[0] not in default_out:   # still a bundle (a surface): not a field
            names[k] = r
    flat["names"] = names
    exp.doc = flat
    return exp


def _height_params(h, nid, name) -> dict:
    """IR height object -> stack_height params."""
    if not isinstance(h, dict) or not isinstance(h.get("mode"), str):
        raise StackError("E216", f"layer '{name}': params.height must be an object with a mode", node=nid)
    mode = h["mode"]
    if mode not in HEIGHT_MODES:
        raise StackError("E216", f"layer '{name}': unknown height mode {mode!r}", node=nid,
                         hint="modes: " + ", ".join(HEIGHT_MODES))
    allowed = {p.name: p for p in HEIGHT_MODES[mode]}
    bad = set(h) - set(allowed) - {"mode"}
    if bad:
        raise StackError("E216", f"layer '{name}': {mode}() has no parameter(s) {sorted(bad)}", node=nid)
    vals = {}
    for pn, p in allowed.items():
        v = h.get(pn, p.default)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v:
            raise StackError("E205", f"layer '{name}': {mode}({pn}={v!r}) is not a number", node=nid)
        if pn in OPTIONAL_HEIGHT and not p.lo <= v <= p.hi:
            raise StackError("E205", f"layer '{name}': {mode}({pn}={v!r}) is outside [{p.lo}, {p.hi}]", node=nid)
        vals[pn] = float(v)
    out = {"mode": mode, "amount": 1.0, "level": 0.0, "scale": 1.0, "range": 1.0, "softness": 0.0,
           "follow": 0.0, "fillet": 0.0, "covers": 0.0, "ragged": 0.0}
    if mode == "add":
        out["amount"] = vals["thickness"]
    elif mode == "subtract":
        out["amount"] = vals["depth"]
    else:
        for k in ("level", "scale", "range", "softness", "follow", "fillet", "covers", "ragged"):
            if k in vals:
                out[k] = vals[k]
    return out


def material_info(exp: Expanded, fields: dict, size, covered: int | None = None) -> tuple[dict, list[dict]]:
    """EvalResult.material and the statistics warnings, from the internal fields
    (``internal_refs`` key -> array). ``covered``: the atlas's covered texel count (atlas
    materials report percentages of the islands, not of the square)."""
    m = exp.material
    rng = fields["range"].reshape(-1)
    lo, hi = float(rng[0]), float(rng[1])
    n = float(size[0]) * float(size[1])
    atlas = bool(m.get("atlas"))
    if atlas and covered:
        n = float(covered)
    # an atlas layer on one small part (a latch) is meant to cover little of the mesh
    nearly_empty = NEARLY_EMPTY_ATLAS if atlas else NEARLY_EMPTY
    where = "of the mesh" if atlas else "of the tile"
    layers, warns = [], []
    for L in exp.layers:
        s = fields[f"stats:{L.index}"].reshape(-1)
        mask_mean, cov, vis = float(s[0]) / n, float(s[1]) / n, float(s[2]) / n
        rec = {"name": L.name, "index": L.index, "node": L.node, "mode": L.mode,
               "channels": list(L.channels),
               "coverage": round(100.0 * cov, 3), "visible": round(100.0 * vis, 3),
               "mask_mean": round(100.0 * mask_mean, 3),
               "over_half": round(100.0 * float(s[3]) / n, 3) if s.size > 3 else None,
               "mask": f"{L.node}.mask", "alpha": f"{L.node}.alpha"}
        if f"top:{L.index}" in fields:
            rec["on_top"] = round(100.0 * float(fields[f"top:{L.index}"].reshape(-1)[0]) / n, 3)
        if L.small:
            rec["small"] = True
        layers.append(rec)
        data = {"layer": L.name, "coverage": rec["coverage"], "visible": rec["visible"],
                "mode": L.mode, "mask_mean": rec["mask_mean"]}
        empty = cov * n < 1.0          # less than one texel's worth in total
        if ((cov < nearly_empty and not L.small) or (L.small and empty)) and not L.off:
            what = "covers nothing at all" if empty else "covers almost nothing"
            hint = ("check its mask (levels, threshold or a mask_of() that is empty)"
                    + (" and the level: the layer shows only where level + scale * its own height is "
                       + {"height_max": "above", "height_min": "below"}.get(L.mode, "near")
                       + " the height below (raw height units)" if L.mode in ("height_max", "height_min",
                                                                              "height_blend") else "")
                    + ("" if L.small else "; if the layer is meant to be small (nails, cracks, rust "
                                         "spots), mark it layer(..., small=True)"))
            warns.append(_warn("W210", f"layer '{L.name}' {what} ({100 * cov:.2f}% {where})",
                               L.node, hint, {**data, "small": L.small}))
        elif (cov >= nearly_empty and L.channels and vis < nearly_empty
              and vis <= HIDDEN_VISIBLE * cov):
            hidden = 100.0 * (1.0 - vis / cov)
            warns.append(_warn("W212", f"layer '{L.name}' is hidden by the layers above it: {hidden:.0f}% of "
                                       f"it is overwritten ({100 * cov:.1f}% coverage, {100 * vis:.2f}% visible)",
                               L.node, "a later layer overwrites every channel this layer sets where it "
                                       "shows; lower that layer's mask or opacity, or remove this one",
                               {**data, "hidden_pct": round(hidden, 1)}))
    if exp.height_set and hi - lo <= FLAT_HEIGHT * max(1.0, abs(hi), abs(lo)):
        warns.append(_warn("W230", "the material's height is flat", m["node"],
                           "normals and ao come from the height: give the base or a layer a height "
                           "profile, or use add()/subtract() with a mask that varies",
                           {"height_range": [lo, hi]}))
    measured = [lo, hi]
    fixed = m.get("fixed_range")
    if fixed is not None:
        flo, fhi = fixed
        slack = 1e-6 * max(1.0, abs(flo), abs(fhi))
        if lo < flo - slack or hi > fhi + slack:
            warns.append(_warn("W231", f"the height ({lo:.4g} to {hi:.4g}) leaves height_range "
                                       f"({flo:.4g} to {fhi:.4g}); it is clipped there", m["node"],
                               "widen material(height_range=...) to cover the height, or leave it out "
                               "to normalise to the height's own range",
                               {"height_range": [flo, fhi], "measured_range": measured}))
        lo, hi = flo, fhi
    if "top:base" in fields:
        base_on_top = round(100.0 * float(fields["top:base"].reshape(-1)[0]) / n, 3)
    else:
        base_on_top = None
    info = {"relief": m["relief"], "wrap": m["wrap"], "ao_radius": m["ao_radius"],
            "height_range": [lo, hi], "depth": (hi - lo) * m["relief"],
            "normal": {"space": "tangent", "convention": "dx", "encoding": "xyz"},
            "layers": layers}
    if m.get("detail"):
        # the normal carries a scan's normal-map detail on top of the height's slope (internals 10.2)
        info["normal"]["detail"] = True
    if m.get("atlas"):
        # heights are metres; relief does not apply
        info.update({"relief": None, "depth": hi - lo, "height_units": "metres",
                     "normal": {"space": "tangent", "convention": "dx", "encoding": "xyz",
                                "frame": "genTangSpace per triangle"},
                     "gutter_filled": bool(m.get("fill"))})
    if base_on_top is not None:
        info["base_on_top"] = base_on_top
    if m.get("tile_size"):
        ts = m["tile_size"]
        info["tile_size"] = [float(ts[0]), float(ts[1])] if isinstance(ts, (list, tuple)) else float(ts)
    if m.get("tile") == "x":
        # a strip: repeats across only; filters clamp at the top and bottom edge
        info["tile"] = "x"
    if fixed is not None:
        info["measured_range"] = measured
        info["height_range_fixed"] = True
    return info, warns


def _height_range(v, node) -> list[float]:
    """material(height_range=(lo, hi)) from the IR: two finite numbers with lo < hi (E205)."""
    if not (isinstance(v, (list, tuple)) and len(v) == 2
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)):
        raise StackError("E205", f"material: height_range {v!r} is not a pair of numbers", node=node,
                         hint="height_range=(lo, hi) in raw height units, lo < hi")
    lo, hi = float(v[0]), float(v[1])
    lim = HEIGHT_RANGE_MAX
    if not (-lim <= lo < hi <= lim):          # also refuses NaN
        raise StackError("E205", f"material: height_range ({lo!r}, {hi!r}) needs lo < hi within "
                                 f"[-{lim:g}, {lim:g}]", node=node,
                         hint="height_range=(lo, hi) in raw height units, lo < hi",
                         data={"param": "height_range", "value": [lo, hi]})
    return [lo, hi]


def _warn(code, message, node, hint, data):
    return {"code": code, "severity": "warning", "message": message, "node": node, "hint": hint,
            "data": data}
