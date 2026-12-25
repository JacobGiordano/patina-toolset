"""The adapter between an evaluation result and the preview: ``PreviewMaterial``.

This is the ONE place that knows how the evaluated material looks (the layer stack's result,
docs/internals.md, section 10). Everything else in ``patina.preview`` reads only the
canonical form below, so a change in the stack's result shape is a change here and nowhere else.

Stack result (``evaluate(doc)`` on a recipe with ``material(...)``):

- ``fields``: albedo/emissive Color (h, w, 4) linear; roughness, metallic, opacity, ao Gray;
  height Gray **normalised** to 0..1; normal Vec3 (h, w, 4) unit tangent XYZ, DirectX (+y down).
- ``EvalResult.material``: ``{"relief", "height_range": [lo, hi], "depth", "normal": {...},
  "layers": [{"name", "coverage" (percent), "visible", "mask_mean", "alpha_max", "mask",
  "alpha", ...}]}``.
- ``evaluate(outputs=["layer:<name>.mask" | ".alpha" | ".<channel>", "base.<channel>"])``.

Canonical form here (all float32, row 0 = top, x right, y down; internals 3.2):

| channel    | shape     | meaning |
|------------|-----------|---------|
| albedo     | (h, w, 3) | linear RGB |
| normal     | (h, w, 3) | unit tangent-space vector, +x right, +y down the image (DirectX), +z out |
| roughness  | (h, w)    | 0..1 |
| metallic   | (h, w)    | 0..1 |
| height     | (h, w)    | normalised 0..1 (``depth`` = tile-width fraction of the full 0..1 range) |
| ao         | (h, w)    | 0..1, 1 = open |
| emissive   | (h, w, 3) | linear RGB |
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from patina.core.diagnostics import Diagnostic

# --------------------------------------------------------------------------- adapter constants
LAYER_NODE = "layer"
DEFAULT_RELIEF = 0.02
CHANNELS = ("albedo", "normal", "roughness", "metallic", "height", "ao", "emissive")
STACK_CHANNELS = CHANNELS + ("opacity", "curvature")
DEFAULTS = {"albedo": 0.5, "roughness": 0.5, "metallic": 0.0, "height": 0.0, "ao": 1.0,
            "emissive": 0.0}
LAYER_PARTS = ("mask", "alpha")
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


@dataclass
class LayerStat:
    """Per-layer numbers shown in the readout (percent values, as the stack reports them)."""

    name: str
    coverage: float                  # percent: mean of the final alpha
    visible: float | None = None     # percent not covered later by layers writing the same channels
    mask_mean: float | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class PreviewMaterial:
    kind: str                                    # "material" or "field"
    channels: dict[str, np.ndarray]
    types: dict[str, str] = field(default_factory=dict)   # source field type per channel
    depth: float = DEFAULT_RELIEF                # tile-width fraction of the 0..1 height range
    relief: float = DEFAULT_RELIEF
    height_range: tuple[float, float] = (0.0, 1.0)
    layers: list[LayerStat] = field(default_factory=list)
    derived: set[str] = field(default_factory=set)        # channels filled by defaults/derivation
    name: str = ""
    # per texel the uppermost layer with alpha > 0.5 (-1 = base) and the layer names; set only when a
    # warning needs to say which layer is responsible (W250), see patina.core.explain
    tops: np.ndarray | None = None
    base_on_top: float | None = None     # percent of the tile where no layer covers the base
    top_names: list[str] = field(default_factory=list)
    tile_size: float | None = None       # material(tile_size=metres): readouts in millimetres
    strip: bool = False                  # material(tile="x"): repeats across only; the tiled view shows a row
    atlas: bool = False                  # material(tile="none"): laid out on a mesh, nothing repeats
    notes: list[str] = field(default_factory=list)   # readout notes under the layer coverage (dark albedo)
    # the last material_warnings result and what it was computed from (patina.preview.stats): the CLI
    # asks once before the sheet (does W240/W250 fire?) and the sheet asks again
    warnings_memo: tuple | None = field(default=None, repr=False, compare=False)

    @property
    def size(self) -> int:
        return int(next(iter(self.channels.values())).shape[0])

    @property
    def field(self) -> np.ndarray:
        return self.channels["field"]

    @property
    def field_type(self) -> str:
        return self.types.get("field", "Gray")


# --------------------------------------------------------------------------- conversions


def _f32(a) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def _rgb(a) -> np.ndarray:
    a = _f32(a)
    if a.ndim == 2:
        return np.repeat(a[..., None], 3, axis=-1)
    return np.ascontiguousarray(a[..., :3])


def _gray(a) -> np.ndarray:
    a = _f32(a)
    if a.ndim == 3:  # a colour given for a gray channel: its luminance
        return np.ascontiguousarray(a[..., :3] @ LUMA)
    return a


def unit(v: np.ndarray) -> np.ndarray:
    v = _f32(v)[..., :3]
    return _f32(v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12))


def normal_from_height(height: np.ndarray, depth: float) -> np.ndarray:
    """Wrapped central differences, +y down. ``depth``: tile-width fraction per height unit."""
    h = _f32(height).astype(np.float64)
    k = depth * h.shape[0] * 0.5   # (h[x+1] - h[x-1]) / 2 texels; a texel is 1/n tile widths
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * k
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * k
    return unit(np.stack([-dx, -dy, np.ones_like(h)], axis=-1))


def normalise_height(h: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    h = _f32(h)
    lo, hi = float(h.min()), float(h.max())
    if hi > lo:
        return _f32((h - lo) / (hi - lo)), (lo, hi)
    return np.zeros_like(h), (lo, hi)


# --------------------------------------------------------------------------- builders


def from_channels(arrays: dict[str, np.ndarray], *, types: dict[str, str] | None = None,
                  relief: float | None = None, height_range=None, depth: float | None = None,
                  layers: list[LayerStat] | None = None, name: str = "material",
                  height_normalised: bool = False) -> PreviewMaterial:
    """Canonical PreviewMaterial from raw channel arrays (any subset of CHANNELS + opacity).

    ``height_normalised=False`` (arrays from named recipe values): the height is normalised
    here and its range recorded. ``True`` (the stack's result): ``height_range`` and ``depth``
    come from the material record.
    """
    types = dict(types or {})
    unknown = set(arrays) - set(CHANNELS) - {"opacity"}
    if unknown:
        raise ValueError(f"unknown material channels: {sorted(unknown)}")
    if not arrays:
        raise ValueError("a material needs at least one channel")
    size = next(iter(arrays.values())).shape[0]
    rel = DEFAULT_RELIEF if relief is None else float(relief)
    ch: dict[str, np.ndarray] = {}
    derived: set[str] = set()
    for c in ("albedo", "emissive"):
        if c in arrays:
            ch[c] = _rgb(arrays[c])
        else:
            ch[c] = np.full((size, size, 3), DEFAULTS[c], np.float32)
            derived.add(c)
    for c in ("roughness", "metallic", "ao"):
        if c in arrays:
            ch[c] = _gray(arrays[c])
        else:
            ch[c] = np.full((size, size), DEFAULTS[c], np.float32)
            derived.add(c)
    if "height" in arrays:
        if height_normalised:
            ch["height"] = _gray(arrays["height"])
            hr = tuple(height_range) if height_range is not None else (0.0, 1.0)
        else:
            ch["height"], hr = normalise_height(_gray(arrays["height"]))
    else:
        ch["height"], hr = np.zeros((size, size), np.float32), (0.0, 0.0)
        derived.add("height")
    dep = float(depth) if depth is not None else (hr[1] - hr[0]) * rel
    if "normal" in arrays:
        ch["normal"] = unit(arrays["normal"])
    else:
        ch["normal"] = normal_from_height(ch["height"], dep)
        derived.add("normal")
    if "opacity" in arrays:
        ch["opacity"] = _gray(arrays["opacity"])
    return PreviewMaterial("material", ch, types, dep, rel, (float(hr[0]), float(hr[1])),
                           list(layers or []), derived, name)


def from_field(name: str, arr: np.ndarray, ftype: str | None) -> PreviewMaterial:
    a = np.asarray(arr)
    if ftype is None:
        ftype = "Id" if a.dtype.kind == "u" else ("Gray" if a.ndim == 2 else
                                                  ("Vec2" if a.shape[-1] == 2 else "Color"))
    return PreviewMaterial("field", {"field": a}, {"field": ftype}, name=name)


def material_outputs(doc: dict) -> list[str]:
    """The material channel names of a recipe ([] when it has no material(...))."""
    out = doc.get("outputs") or {}
    return [k for k in out if k in CHANNELS or k == "opacity"]


def _layers_from_record(rec: dict | None) -> list[LayerStat]:
    out = []
    for L in (rec or {}).get("layers", []):
        out.append(LayerStat(str(L.get("name", "")), float(L.get("coverage", 0.0)),
                             L.get("visible"), L.get("mask_mean"),
                             {k: v for k, v in L.items() if k not in ("name", "coverage", "visible",
                                                                      "mask_mean")}))
    return out


def from_eval(doc: dict, res, name: str = "material") -> PreviewMaterial:
    """PreviewMaterial from ``evaluate(doc)`` (every material channel) -- the stack result."""
    rec = getattr(res, "material", None) or {}
    chans = {k: res.fields[k] for k in material_outputs(doc) if k in res.fields}
    types = getattr(res, "types", {}) or {}
    pm = from_channels(
        chans, types={k: types.get(k, "") for k in chans}, relief=rec.get("relief"),
        height_range=rec.get("height_range"), depth=rec.get("depth"),
        layers=_layers_from_record(rec), name=name, height_normalised=bool(rec))
    pm.base_on_top = rec.get("base_on_top")
    pm.tile_size = rec.get("tile_size")
    pm.strip, pm.atlas = doc.get("tile") == "x", doc.get("tile") == "none"
    return pm


# --------------------------------------------------------------------------- inspect: layer:<name>.<part>


class LayerRefError(Exception):
    def __init__(self, diag: Diagnostic):
        super().__init__(diag.message)
        self.diag = diag


def stack_available() -> bool:
    """True when the evaluator expands material/layer bundles (patina.core.stack)."""
    try:
        import patina.core.stack  # noqa: F401
    except ImportError:
        return False
    return True


def is_stack_target(spec: str) -> bool:
    return spec.startswith("layer:") or spec.startswith("base.")


def check_stack_target(doc: dict, spec: str) -> str:
    """Validate 'layer:<name>.<part>' / 'base.<channel>' against the IR; return the name the
    evaluator resolves itself (the stack's expansion knows these names). Raises LayerRefError."""
    from patina.lang.sig import suggest

    if spec.startswith("base."):
        part = spec[len("base."):]
        if part not in STACK_CHANNELS:
            raise LayerRefError(Diagnostic(
                "E211", f"'{spec}': the base has no channel '{part}'",
                f"channels: {', '.join(STACK_CHANNELS)}", data={"target": spec}))
        name = None
    else:
        body = spec[len("layer:"):]
        name, dot, part = body.rpartition(".")
        if not dot or not name or not part:
            raise LayerRefError(Diagnostic(
                "E211", f"'{spec}' needs a part: layer:<name>.mask, layer:<name>.alpha or "
                        "layer:<name>.<channel>",
                f"channels: {', '.join(STACK_CHANNELS)}", data={"target": spec}))
        if part not in LAYER_PARTS and part not in STACK_CHANNELS:
            raise LayerRefError(Diagnostic(
                "E211", f"'{spec}': a layer has no part '{part}'",
                f"use mask, alpha or a channel ({', '.join(STACK_CHANNELS)})", data={"target": spec}))
    layers = [(n.get("params", {}).get("name", ""), n["id"]) for n in doc.get("nodes", [])
              if n.get("type") == LAYER_NODE]
    if not stack_available():
        raise LayerRefError(Diagnostic(
            "E212", f"'{spec}': the layer stack is not available in this patina version yet",
            "inspect a named value of the recipe instead", data={"target": spec}))
    if not layers and not any(n.get("type") == "material" for n in doc.get("nodes", [])):
        raise LayerRefError(Diagnostic(
            "E209", f"'{spec}': the recipe has no material(...)",
            "layer:<name>.<part> and base.<channel> read the layer stack of material(...)",
            data={"target": spec}))
    if name is not None and name not in {n for n, _ in layers}:
        known = [n for n, _ in layers]
        sug = suggest(name, known)
        raise LayerRefError(Diagnostic(
            "E201", f"'{spec}': the recipe has no layer named '{name}'",
            (f"did you mean '{sug[0]}'? " if sug else "") +
            ("layers: " + ", ".join(known) if known else "the material has no layers"),
            data={"name": name, "suggestions": sug}))
    return spec
