"""Channel statistics and the render-time warnings of the preview (internals 8.1).

Warnings are internals 8.2 dicts (code, severity, message, hint, data), the same shape the
evaluator returns, so the CLI prints them all through one path.

Codes raised here: W220 clipped channel, W240 metallic in between, W250 albedo outside a
plausible PBR range, W252 one roughness and no fine relief, W280 normal map very steep, W281 normals not unit length, and E501 for
NaN/Inf in a preview channel (the evaluator already checks node outputs; this guards channels
the preview derives or receives from elsewhere).
"""

from __future__ import annotations

import copy

import numpy as np

from patina.core.quantile import Sorted
from patina.preview.material import LUMA, PreviewMaterial

# Thresholds (fractions of the tile area). Tuned to warn about real mistakes only.
CLIP_ALBEDO = 0.25        # W220: albedo at pure black/white (any component) over this share
CLIP_ROUGHNESS = 0.5      # W220: roughness exactly 0 or 1 over this share
METAL_MID = (0.1, 0.9)    # W240 band
METAL_MID_SHARE = 0.2
DIELECTRIC_LUMA = (0.012, 0.9)   # W250: linear luminance; ~sRGB 28..243
METAL_LUMA_MIN = 0.18     # W250: linear luminance of metal albedo (~sRGB 118)
ALBEDO_BAD_SHARE = 0.1
METAL_PURE = (0.1, 0.9)   # W250 judges only clear non-metal (<= 0.1) and metal (>= 0.9) texels
AREA_MIN = 0.01           # ... and only when that kind covers at least 1% of the tile
STEEP_Z = 0.3             # W280: normal z below this = slope steeper than ~73 degrees
STEEP_SHARE = 0.02
UNIT_TOL = 0.05           # W281
EVEN_GLOSS = 0.0015       # W252: spread of the roughness; a quarter of the least any scanned surface has (0.0055)
FINE_CYCLES = 32          # ... and relief finer than 1/32 of the tile
FINE_SLOPE = 0.45         # ... whose middle slope is under this, in degrees; half of the least any scanned solid surface has (0.89)
FINE_SIZE = 256           # ... measured at this size; smaller previews cannot tell
EPS = 1e-6

COMPONENTS = {"Gray": ("",), "Color": ("r", "g", "b"), "Vec2": ("x", "y"), "Vec3": ("x", "y", "z"),
              "Id": ("",)}


def _diag(code, message, hint=None, data=None) -> dict:
    d = {"code": code, "severity": {"E": "error", "W": "warning", "I": "info"}[code[0]],
         "message": message}
    if hint:
        d["hint"] = hint
    if data:
        d["data"] = data
    return d


def _r(x: float, nd: int = 6) -> float:
    return float(round(float(x), nd))


def component_stats(c: np.ndarray, unit_range: bool) -> dict:
    c = np.asarray(c).ravel()
    if c.dtype != np.float32:
        c = c.astype(np.float64)
    s = Sorted(c)       # one sort, then the percentiles by lookup: np.percentile's numbers (quantile.py)
    p1, p50, p99 = s.percentile([1, 50, 99])
    d = {"min": _r(c.min()), "max": _r(c.max()), "mean": _r(c.mean(dtype=np.float64)), "p1": _r(p1),
         "p50": _r(p50), "p99": _r(p99)}
    if unit_range:
        lo = float(np.mean(c <= EPS))
        hi = float(np.mean(c >= 1 - EPS))
        d["clipped_low_pct"] = _r(100 * lo, 3)
        d["clipped_high_pct"] = _r(100 * hi, 3)
        d["outside_0_1_pct"] = _r(100 * float(np.mean((c < 0) | (c > 1))), 3)
    return d


def field_stats(arr: np.ndarray, ftype: str | None, *, unit_range: bool | None = None) -> dict:
    """Statistics of one field: per component min/max/mean/p1/p50/p99 and, for 0..1 fields,
    the percentage of texels clipped at 0 and at 1.

    ``unit_range`` default: True for Gray and Color, False for vectors, ids and heights.
    """
    a = np.asarray(arr)
    ftype = ftype or ("Gray" if a.ndim == 2 else "Color")
    out: dict = {"type": ftype, "size": [int(a.shape[1]), int(a.shape[0])]}
    if a.dtype.kind == "u":
        # distinct count by sort + neighbour test: same number as np.unique(a).size, without
        # numpy 2's slow hash-based unique
        srt = np.sort(a, axis=None)
        n_ids = int(srt.size and 1 + np.count_nonzero(srt[1:] != srt[:-1]))
        out.update({"distinct_ids": n_ids, "zero_pct": _r(100 * float(np.mean(a == 0)), 3)})
        return out
    if unit_range is None:
        unit_range = ftype in ("Gray", "Color")
    out["nonfinite"] = int((~np.isfinite(a)).sum())
    if out["nonfinite"]:
        a = np.where(np.isfinite(a), a, 0.0)
    names = COMPONENTS.get(ftype, ("",))
    if a.ndim == 2:
        out["components"] = {"": component_stats(a, unit_range)}
    else:
        out["components"] = {n: component_stats(a[..., i], unit_range) for i, n in enumerate(names)
                             if i < a.shape[-1]}
    return out


def histogram(arr: np.ndarray, bins: int = 16, lo: float = 0.0, hi: float = 1.0) -> list[int]:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 3:
        a = a[..., :3] @ LUMA.astype(np.float64)
    h, _ = np.histogram(np.clip(a, lo, hi), bins=bins, range=(lo, hi))
    return [int(x) for x in h]


# --------------------------------------------------------------------------- material


def material_stats(pm: PreviewMaterial) -> dict:
    ch = pm.channels
    s = {
        "albedo": field_stats(ch["albedo"], "Color"),
        "normal": field_stats(ch["normal"], "Vec3"),
        "roughness": field_stats(ch["roughness"], "Gray"),
        "metallic": field_stats(ch["metallic"], "Gray"),
        "height": field_stats(ch["height"], "Gray", unit_range=False),
        "ao": field_stats(ch["ao"], "Gray"),
        "emissive": field_stats(ch["emissive"], "Color"),
    }
    if "opacity" in ch:
        s["opacity"] = field_stats(ch["opacity"], "Gray")
    for k in pm.derived:
        if k in s:
            s[k]["default"] = True
    return s


def nonfinite_errors(pm: PreviewMaterial) -> list[dict]:
    out = []
    for name, a in pm.channels.items():
        a = np.asarray(a)
        if a.dtype.kind != "f":
            continue
        n = int((~np.isfinite(a)).sum())
        if n:
            out.append(_diag("E501", f"preview channel '{name}' has {n} NaN or infinite texels",
                             "inspect the values feeding this channel (division by zero, log or pow "
                             "of a negative value)", {"channel": name, "nonfinite_texels": n}))
    return out


def _warnings_key(pm: PreviewMaterial) -> tuple:
    """What material_warnings reads, by identity (the arrays) and value (the rest)."""
    return (tuple((k, id(v)) for k, v in pm.channels.items()), id(pm.tops), tuple(pm.top_names or ()),
            frozenset(pm.derived), pm.depth,
            tuple((id(L), L.name, tuple(L.extra.get("channels") or ())) for L in pm.layers))


def material_warnings(pm: PreviewMaterial) -> list[dict]:
    """Render-time W2xx warnings from the channel values. Asked twice for one sheet (the CLI checks
    whether W240/W250 fire before the sheet, then the sheet itself), so the result is kept on ``pm``
    while nothing it reads has changed; each call gets its own copy."""
    key = _warnings_key(pm)
    memo = pm.warnings_memo
    if memo is not None and memo[0] == key:
        return copy.deepcopy(memo[1])
    w = _material_warnings(pm)
    # the arrays are held with the key, so their ids cannot be reused by new arrays while it is kept
    pm.warnings_memo = (key, copy.deepcopy(w), list(pm.channels.values()), pm.tops, list(pm.layers))
    return w


def _material_warnings(pm: PreviewMaterial) -> list[dict]:
    ch = pm.channels
    w: list[dict] = []
    alb = np.asarray(ch["albedo"], np.float32)
    met = np.asarray(ch["metallic"], np.float32)
    rough = np.asarray(ch["roughness"], np.float32)

    if "albedo" not in pm.derived:
        clipped = float(np.mean(np.any((alb <= EPS) | (alb >= 1 - EPS), axis=-1)))
        if clipped > CLIP_ALBEDO:
            w.append(_diag("W220", f"albedo is clipped to pure black or white on {100 * clipped:.0f}% "
                                   "of the surface", "keep albedo colours inside 0..1 (levels "
                                   "out_lo/out_hi, or a darker/lighter ramp stop)",
                           {"channel": "albedo", "clipped_pct": _r(100 * clipped, 2)}))
    if "roughness" not in pm.derived:
        clipped = float(np.mean((rough <= EPS) | (rough >= 1 - EPS)))
        if clipped > CLIP_ROUGHNESS:
            w.append(_diag("W220", f"roughness is clipped flat at 0 or 1 on {100 * clipped:.0f}% "
                                   "of the surface", "a mirror-smooth (0) or fully rough (1) surface "
                                   "is rare; map roughness into about 0.05..0.95",
                           {"channel": "roughness", "clipped_pct": _r(100 * clipped, 2)}))

    if "metallic" not in pm.derived:
        mid = float(np.mean((met > METAL_MID[0]) & (met < METAL_MID[1])))
        if mid > METAL_MID_SHARE:
            mid_m = (met > METAL_MID[0]) & (met < METAL_MID[1])
            hint = ("metallic should be 0 (paint, rust, dirt) or 1 (bare metal) almost everywhere; a layer that "
                    "sets metallic with a soft mask blends it: harden that mask (smoothstep over a narrow band, "
                    "e.g. smoothstep(0.48, 0.52), with fine noise added before it). For dirt on bare metal use two "
                    "layers: a light multiply film that sets no metallic (factor 0.7 or more, so the metal stays "
                    "sRGB 120 or brighter, W250) and a hard-masked metallic=0 layer for the thick dirt")
            data = {"share_pct": _r(100 * mid, 2)}
            by = _attribution(pm, mid_m, alb)
            if by:
                sets = [L.name for L in pm.layers if "metallic" in (L.extra.get("channels") or [])]
                soft = [b["layer"] for b in by[:3] if b["layer"] in sets]
                hint = f"{_by_text(by)}" + (f"; {', '.join(repr(n) for n in soft)} set metallic" if soft else "") \
                    + f"; {hint}"
                data["by_layer"] = by
            w.append(_diag("W240", f"metallic is between 0.1 and 0.9 on {100 * mid:.0f}% of the surface",
                           hint, data))

    if "albedo" not in pm.derived:
        lum = alb[..., :3] @ LUMA
        diel = met <= METAL_PURE[0]          # transitions between metal and paint are left out
        metal = met >= METAL_PURE[1]
        area = met.size
        if diel.sum() > AREA_MIN * area:
            low = diel & (lum < DIELECTRIC_LUMA[0])
            high = diel & (lum > DIELECTRIC_LUMA[1])
            nd = float(diel.sum())
            bad = float(low.sum() + high.sum()) / nd
            if bad > ALBEDO_BAD_SHARE:
                parts = ([f"darker than charcoal on {100 * low.sum() / nd:.0f}%"] if low.any() else []) + \
                    ([f"brighter than snow on {100 * high.sum() / nd:.0f}%"] if high.any() else [])
                hint = "keep non-metal albedo between about sRGB 30 and 240 (#1e1e1e..#f0f0f0)"
                data = {"share_pct": _r(100 * bad, 2), "kind": "dielectric",
                        "dark_pct": _r(100 * low.sum() / nd, 2), "bright_pct": _r(100 * high.sum() / nd, 2)}
                by = _attribution(pm, low | high, alb)
                if by:
                    hint = f"{_by_text(by)}; {hint}"
                    data["by_layer"] = by
                w.append(_diag("W250", "non-metal albedo is " + " and ".join(parts) + " of the non-metal area",
                               hint, data))
        if metal.sum() > AREA_MIN * area:
            dark_m = metal & (lum < METAL_LUMA_MIN)
            dark = float(dark_m.sum()) / float(metal.sum())
            if dark > ALBEDO_BAD_SHARE:
                hint = ("bare metals reflect a lot: use albedo of about sRGB 120 or brighter where metallic is 1; "
                        "make worn or dull metal rougher rather than darker, and darken dirty metal with a light "
                        "multiply film (factor 0.7 or more) or a hard-masked metallic=0 dirt layer")
                data = {"share_pct": _r(100 * dark, 2), "kind": "metal"}
                by = _attribution(pm, dark_m, alb)
                if by:
                    keeps = [L.name for L in pm.layers if "metallic" not in (L.extra.get("channels") or ["metallic"])]
                    stuck = [b["layer"] for b in by[:3] if b["layer"] in keeps]
                    hint = f"{_by_text(by)}; {hint}"
                    if stuck:
                        hint += ("; " + ", ".join(repr(n) for n in stuck) + " set no metallic, so the metal "
                                 "below stays metallic under them: lighten them (a multiply factor of 0.7 or "
                                 "more), or give the thick part metallic=0 in a layer with a hard mask (a soft "
                                 "mask with metallic=0 gives in-between metallic, W240)")
                    data["by_layer"] = by
                w.append(_diag("W250", f"metal albedo is too dark on {100 * dark:.0f}% of the metal area",
                               hint, data))

    if "roughness" not in pm.derived and min(rough.shape) >= FINE_SIZE and float(rough.std()) < EVEN_GLOSS:
        slope = _fine_slope(np.asarray(ch["normal"], np.float32))
        if slope < FINE_SLOPE:
            w.append(_diag("W252", f"it will look like plastic: the roughness is {float(rough.mean()):.2f} everywhere and there is no fine relief",
                           "let wear, dirt and grain change the roughness (roughness=0.6 + 0.1 * grain), and give the height fine detail "
                           "(fine_detail(...), or an fbm with a high frequency)",
                           {"roughness_spread": _r(rough.std()), "fine_slope_deg": _r(slope, 2)}))

    nrm = np.asarray(ch["normal"], np.float32)
    length = np.linalg.norm(nrm, axis=-1)
    off = float(np.max(np.abs(length - 1.0)))
    if off > UNIT_TOL:
        w.append(_diag("W281", f"normal vectors are not unit length (off by up to {off:.2f})",
                       "this is a patina bug if the normal came from material(); report it",
                       {"max_error": _r(off, 4)}))
    steep = float(np.mean(nrm[..., 2] / np.maximum(length, 1e-12) < STEEP_Z))
    if steep > STEEP_SHARE:
        w.append(_diag("W280", f"the normal map is very steep: {100 * steep:.1f}% of the surface "
                               "slopes more than 73 degrees",
                       "lower material(relief=...) or soften sharp height steps (blur, bevel)",
                       {"steep_pct": _r(100 * steep, 2), "depth": _r(pm.depth, 6)}))
    return w


def _fine_slope(n: np.ndarray) -> float:
    """The middle (median) slope of the relief finer than 1/32 of the tile, in degrees; a few hard edges do not count."""
    s = FINE_SIZE
    ky, kx = n.shape[0] // s, n.shape[1] // s
    n = n[:ky * s, :kx * s, :3].reshape(s, ky, s, kx, 3).mean((1, 3))
    r = np.hypot(np.fft.fftfreq(s)[:, None], np.fft.rfftfreq(s)[None]) * s
    xy = [np.fft.irfft2(np.fft.rfft2(n[..., i] / np.maximum(n[..., 2], 0.08)) * (r >= FINE_CYCLES), s=(s, s)) for i in (0, 1)]
    return float(np.degrees(np.arctan(np.median(np.hypot(*xy)))))


# --------------------------------------------------------------------------- A/B deltas


def _attribution(pm: PreviewMaterial, bad: np.ndarray, alb: np.ndarray) -> list[dict]:
    """Which layer is on top where ``bad`` is set, when the caller worked out the tops (else [])."""
    if pm.tops is None or pm.tops.shape != bad.shape:
        return []
    from patina.core.explain import attribute

    return attribute(bad, pm.tops, pm.top_names, alb)


def _by_text(by: list[dict]) -> str:
    parts = [f"{b['layer'] if b['layer'] == 'base' else 'layer ' + repr(b['layer'])} {b['share_pct']:.0f}% "
             f"(typical {b['colour']})" for b in by[:3]]
    return "on top there: " + ", ".join(parts)


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float64)[..., :3]
    b = np.asarray(b, np.float64)[..., :3]
    # atan2(|a x b|, a . b): exact 0 for equal vectors, unlike arccos near 1
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1)))


def delta_map(a: np.ndarray, b: np.ndarray, channel: str) -> np.ndarray:
    """Per-texel absolute difference: max over colour components, degrees for normals."""
    if channel == "normal":
        return _angle_deg(a, b).astype(np.float32)
    d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))
    if d.ndim == 3:
        d = d.max(axis=-1)
    return d.astype(np.float32)


def delta_stats(a: np.ndarray, b: np.ndarray, channel: str) -> dict:
    d = delta_map(a, b, channel).astype(np.float64)
    thr = 0.5 if channel == "normal" else 1.0 / 255.0
    return {"mean_abs": _r(d.mean()), "max_abs": _r(d.max()), "rms": _r(np.sqrt(np.mean(d * d))),
            "changed_pct": _r(100 * float(np.mean(d > thr)), 3),
            "unit": "degrees" if channel == "normal" else "value"}
