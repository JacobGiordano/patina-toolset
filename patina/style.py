"""Project-wide Art Style / Style Bible system (`patina style`).

Keeps materials across an entire project (e.g. Fallout 4 RTX) visually cohesive by pairing
human/LLM art direction (era, age, anchor palette, rules, preferred scans) with objective
PBR numeric guardrails checked against rendered maps.

Style resolution order:
  1. Explicit name or path passed via ``--style`` (file path or built-in name under ``styles/``)
  2. Nearest ``patina.style.json`` walking up from ``start_dir`` (or CWD)
  3. ``$PATINA_STYLE`` environment variable (name or path)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from patina.preview import analyze as AN

REPO = Path(__file__).resolve().parent.parent
STYLES_DIR = REPO / "styles"
LOCAL_STYLE_NAME = "patina.style.json"


def builtin_styles() -> list[Path]:
    if not STYLES_DIR.is_dir():
        return []
    return sorted(STYLES_DIR.glob("*.json"))


def find_local_style(start_dir: str | Path | None = None) -> Path | None:
    cur = Path(start_dir).resolve() if start_dir else Path.cwd().resolve()
    if cur.is_file():
        cur = cur.parent
    for parent in (cur, *cur.parents):
        cand = parent / LOCAL_STYLE_NAME
        if cand.is_file():
            return cand
    return None


def resolve_style_path(spec: str | Path | None = None, start_dir: str | Path | None = None) -> Path | None:
    if spec is not None and str(spec).strip():
        p = Path(spec).expanduser()
        if p.is_file():
            return p.resolve()
        built = STYLES_DIR / f"{Path(str(spec)).stem}.json"
        if built.is_file():
            return built.resolve()
        raise FileNotFoundError(f"style not found: '{spec}' (checked file path and {STYLES_DIR})")
    local = find_local_style(start_dir)
    if local is not None:
        return local
    env = os.environ.get("PATINA_STYLE", "").strip()
    if env:
        return resolve_style_path(env, start_dir=start_dir)
    return None


def load_style(spec: str | Path | None = None, start_dir: str | Path | None = None) -> tuple[dict[str, Any], Path]:
    path = resolve_style_path(spec, start_dir=start_dir)
    if path is None:
        names = ", ".join(p.stem for p in builtin_styles()) or "(none)"
        raise FileNotFoundError(
            f"no active project style found (no {LOCAL_STYLE_NAME} in parent folders and no --style given). "
            f"Built-in styles: {names}. Run `patina style init fallout4_rtx` to set one for this project."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("id", path.stem)
    return data, path


def list_styles_info(start_dir: str | Path | None = None) -> dict[str, Any]:
    local = find_local_style(start_dir)
    items = []
    for p in builtin_styles():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            d = {}
        items.append({
            "id": p.stem,
            "name": d.get("name", p.stem),
            "summary": d.get("aesthetic", ""),
            "path": str(p.resolve()),
        })
    return {
        "active_local": str(local) if local else None,
        "env_default": os.environ.get("PATINA_STYLE") or None,
        "builtin": items,
    }


def format_style(style: dict[str, Any], path: Path | None = None) -> str:
    src = f" ({path})" if path else ""
    lines = [
        f"== Project Art Style: {style.get('name', style.get('id', 'unnamed'))}{src}",
        f"Era / Age: {style.get('era', 'unspecified')} | {style.get('age', 'unspecified')}",
        f"Aesthetic: {style.get('aesthetic', '')}",
        f"Colour temperature / harmony: {style.get('colour_harmony', 'neutral')}",
    ]
    anchors = style.get("anchor_palette") or {}
    if anchors:
        lines.append("Shared world anchor palette (keep grime/dust/rust/stone cohesive across assets):")
        for role, hx in anchors.items():
            lines.append(f"  - {role:<18} {hx}")
    g = style.get("guardrails") or {}
    if g:
        lines.append("Enforced PBR guardrails:")
        if "albedo_srgb_range" in g:
            lo, hi = g["albedo_srgb_range"]
            lines.append(f"  - Albedo sRGB range (p1..p99): {lo}..{hi}")
        if "saturation_max_p95" in g:
            lines.append(f"  - Max non-metal saturation (p95): {g['saturation_max_p95']:.2f}")
        if "roughness_nonmetal_min_p50" in g or "roughness_nonmetal_max_p50" in g:
            rlo = g.get("roughness_nonmetal_min_p50", 0.0)
            rhi = g.get("roughness_nonmetal_max_p50", 1.0)
            lines.append(f"  - Non-metal median roughness (p50): {rlo:.2f}..{rhi:.2f}")
        if "min_normal_hp_std" in g:
            lines.append(f"  - Min high-frequency normal micro-relief (hp_std): {g['min_normal_hp_std']:.3f}")
        if "max_mid_metallic_pct" in g:
            lines.append(f"  - Max unphysical mid-metallic (0.15..0.85): {g['max_mid_metallic_pct']:.1f}%")
    rules = style.get("rules") or []
    if rules:
        lines.append("Art direction rules:")
        for r in rules:
            lines.append(f"  - {r}")
    return "\n".join(lines)


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055)


def fine_relief(normal: np.ndarray) -> float:
    """Spread of the finest relief of a normal map of unit vectors (-1..1), what is under about 1/300 of the tile. Measured at 512 pixels,
    so 1024 and 2048 give the same number; smaller maps cannot show all of it."""
    n = normal.shape[0]
    xy = normal[..., :2].astype(np.float32)
    if n > 512 and n % 512 == 0 and normal.shape[1] == n:
        xy = xy.reshape(512, n // 512, 512, n // 512, 2).mean((1, 3))
    rest = [xy[..., i] - AN._blur3(xy[..., i], passes=4) for i in (0, 1)]
    return float(np.sqrt(np.mean(rest[0] ** 2 + rest[1] ** 2)))


def check_maps_against_style(maps: dict[str, np.ndarray], style: dict[str, Any], *,
                             albedo_is_srgb: bool = False) -> dict[str, Any]:
    """Measure rendered PBR maps against a project art style's numeric guardrails. normal: unit vectors (-1..1), as the evaluator
    gives them, not the 0..1 of a PNG."""
    albedo = maps["albedo"][..., :3].astype(np.float32)
    alb_srgb = np.clip(albedo, 0.0, 1.0) if albedo_is_srgb else _linear_to_srgb(albedo)
    rough = np.clip(maps["roughness"].astype(np.float32), 0.0, 1.0)
    metal = np.clip(maps["metallic"].astype(np.float32), 0.0, 1.0)
    normal = maps["normal"].astype(np.float32)

    lum = AN.luminance(alb_srgb)
    sat = AN.saturation(alb_srgb)
    nonmetal = metal < 0.25
    has_nonmetal = bool(nonmetal.mean() > 0.05)

    p1_srgb = float(np.percentile(lum, 1) * 255.0)
    p99_srgb = float(np.percentile(lum, 99) * 255.0)
    sat_p95 = float(np.percentile(sat[nonmetal], 95)) if has_nonmetal else float(np.percentile(sat, 95))
    rough_nm_p50 = float(np.percentile(rough[nonmetal], 50)) if has_nonmetal else float(np.percentile(rough, 50))
    mid_metal_pct = float(((metal > 0.15) & (metal < 0.85)).mean() * 100.0)

    normal_hp_std = fine_relief(normal)

    g = style.get("guardrails") or {}
    flags: list[str] = []

    if "albedo_srgb_range" in g:
        lo, hi = g["albedo_srgb_range"]
        if p1_srgb < lo:
            flags.append(f"albedo too dark (p1 sRGB {p1_srgb:.0f} < style floor {lo})")
        if p99_srgb > hi:
            flags.append(f"albedo too bright (p99 sRGB {p99_srgb:.0f} > style ceiling {hi})")
    if "saturation_max_p95" in g and sat_p95 > float(g["saturation_max_p95"]):
        flags.append(f"oversaturated for style (non-metal sat p95 {sat_p95:.2f} > {g['saturation_max_p95']:.2f})")
    if has_nonmetal:
        if "roughness_nonmetal_min_p50" in g and rough_nm_p50 < float(g["roughness_nonmetal_min_p50"]):
            flags.append(
                f"too glossy/wet for style (non-metal roughness p50 {rough_nm_p50:.2f} < {g['roughness_nonmetal_min_p50']:.2f})"
            )
        if "roughness_nonmetal_max_p50" in g and rough_nm_p50 > float(g["roughness_nonmetal_max_p50"]):
            flags.append(
                f"too matte/chalky for style (non-metal roughness p50 {rough_nm_p50:.2f} > {g['roughness_nonmetal_max_p50']:.2f})"
            )
    if "min_normal_hp_std" in g and normal_hp_std < float(g["min_normal_hp_std"]):
        flags.append(
            f"flat/plastic micro-relief (normal hp_std {normal_hp_std:.3f} < {g['min_normal_hp_std']:.3f}; add scan(...) or fine relief)"
        )
    if "max_mid_metallic_pct" in g and mid_metal_pct > float(g["max_mid_metallic_pct"]):
        flags.append(f"unphysical mid-metallic ({mid_metal_pct:.1f}% > {g['max_mid_metallic_pct']:.1f}%)")

    metrics = {
        "albedo_srgb_p1": round(p1_srgb, 1),
        "albedo_srgb_p99": round(p99_srgb, 1),
        "saturation_p95": round(sat_p95, 3),
        "roughness_nonmetal_p50": round(rough_nm_p50, 3),
        "normal_hp_std": round(normal_hp_std, 4),
        "mid_metallic_pct": round(mid_metal_pct, 2),
        "nonmetal_share_pct": round(float(nonmetal.mean() * 100.0), 1),
    }
    return {
        "ok": len(flags) == 0,
        "style_id": style.get("id", "unknown"),
        "style_name": style.get("name", style.get("id", "unknown")),
        "metrics": metrics,
        "flags": flags,
    }


def format_style_check(result: dict[str, Any], recipe_name: str = "") -> str:
    m = result["metrics"]
    hdr = f"== Style Check: {recipe_name} against '{result['style_name']}'" if recipe_name else f"== Style Check against '{result['style_name']}'"
    lines = [
        hdr,
        f"  albedo sRGB p1..p99: {m['albedo_srgb_p1']:.0f}..{m['albedo_srgb_p99']:.0f}  |  "
        f"sat p95: {m['saturation_p95']:.2f}  |  "
        f"non-metal rough p50: {m['roughness_nonmetal_p50']:.2f}  |  "
        f"normal hp_std: {m['normal_hp_std']:.3f}",
    ]
    if result["flags"]:
        lines.append(f"STYLE FLAGS ({len(result['flags'])}):")
        for fl in result["flags"]:
            lines.append(f"  - {fl}")
    else:
        lines.append("STYLE FLAGS (0): passes project style guardrails.")
    return "\n".join(lines)
