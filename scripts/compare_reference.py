"""A recipe's material against a reference PBR set OR a single reference image: comparison sheet + metrics.

Usage:
  PATINA_DEVICE=gpu .venv/bin/python scripts/compare_reference.py RECIPE REF_DIR_OR_IMAGE \
      [-o out.png] [--size 1024] [--crop 0.25,0.6] [--json]

If REF is a directory (albedo.png, normal.png, roughness.png, displacement.png), runs the full 4-map PBR
comparison. If REF is a single image file (.png/.jpg/.webp), runs single-image albedo + structure comparison
with auto-selected 1:1 and 2x-zoomed detail crops, Sobel edges, palette comparison, and FFT band flags.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_reference as AR  # noqa: E402


def _srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def render_recipe(path: pathlib.Path, size: int, supersample: int = 2) -> tuple[dict, list[str]]:
    """Recipe -> maps in the reference's units: albedo sRGB 0..1, rough, height, normal 0..1. Supersampled as an export is: a scan
    or photo brought to ``size`` has no jagged edges either."""
    from patina.cli import RecipeErrors, load
    from patina.core.evaluator import evaluate
    from patina.core.diagnostics import format_text

    try:
        doc, _, warnings = load(str(path), require_material=True)
    except RecipeErrors as e:
        print(format_text(e.diagnostics), file=sys.stderr)
        raise SystemExit(1) from None
    res = evaluate(doc, size=(size, size), outputs=["albedo", "roughness", "metallic", "height", "normal", "ao"],
                   supersample=supersample)
    f = res.fields
    info = res.material or {}
    maps = {"depth": info.get("depth"), "tile_size": info.get("tile_size"),
            "albedo": _srgb(f["albedo"][..., :3]), "rough": np.clip(f["roughness"], 0, 1).astype(np.float32),
            "metallic": np.clip(f["metallic"], 0, 1).astype(np.float32),
            "height": f["height"].astype(np.float32), "ao": f["ao"].astype(np.float32),
            "normal": np.clip(f["normal"][..., :3] * 0.5 + 0.5, 0, 1).astype(np.float32)}
    notes = [str(w) for w in warnings] + [f"{w.get('code')} {w.get('message')}" for w in res.warnings]
    return maps, notes


def _img(a: np.ndarray) -> Image.Image:
    a = np.clip(a, 0, 1)
    return Image.fromarray(np.round(a * 255).astype(np.uint8), "RGB" if a.ndim == 3 else "L").convert("RGB")


def _stretch(h: np.ndarray) -> np.ndarray:
    lo, hi = float(h.min()), float(h.max())
    return (h - lo) / max(hi - lo, 1e-6)


def raking(normal01: np.ndarray, elev_deg: float = 15.0) -> np.ndarray:
    """Lambert shading of a tangent-space normal map lit from the left at a low angle; flat = 0.5.
    The light lies in the x-z plane, so DirectX and OpenGL maps shade the same."""
    n = normal01 * 2.0 - 1.0
    n = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
    e = np.radians(elev_deg)
    d = -n[..., 0] * np.cos(e) + n[..., 2] * np.sin(e)
    return np.clip(0.5 * np.maximum(d, 0.0) / np.sin(e), 0, 1).astype(np.float32)


def histogram_panel(ref_r: np.ndarray, rec_r: np.ndarray, lo: float, hi: float, t: int,
                    label: str = "roughness") -> Image.Image:
    a = AR.hist32(ref_r, lo, hi)
    b = AR.hist32(rec_r, lo, hi)
    top = max(a.max(), b.max(), 1e-6)
    im = Image.new("RGB", (t, t), (30, 30, 34))
    d = ImageDraw.Draw(im)
    pad = 24
    w = (t - 2 * pad) / 32.0
    H = t - 2 * pad - 20
    for i, v in enumerate(a):
        x0 = pad + i * w
        d.rectangle([x0 + 1, t - pad - v / top * H, x0 + w - 1, t - pad], fill=(120, 150, 200))
    pts = [(pad + (i + 0.5) * w, t - pad - v / top * H) for i, v in enumerate(b)]
    d.line(pts, fill=(250, 170, 60), width=3)
    d.text((pad, 6), f"{label} {lo:.3f} .. {hi:.3f}: reference (bars), recipe (line)", fill=(220, 220, 220))
    return im


def build_sheet(ref: dict, rec: dict, size: int, t: int, crop: tuple[float, float], title: str,
                lo: float, hi: float) -> Image.Image:
    lab = 18
    W = 4 * t
    sheet = Image.new("RGB", (W, 4 * (t + lab)), (24, 24, 26))
    d = ImageDraw.Draw(sheet)

    def put(img, col, row, text):
        sheet.paste(img, (col * t, row * (t + lab) + lab))
        d.text((col * t + 4, row * (t + lab) + 3), text, fill=(220, 220, 220))

    for row, (name, m) in enumerate((("reference", ref), ("recipe", rec))):
        put(_img(m["albedo"]).resize((t, t), Image.Resampling.BOX), 0, row, f"{name} albedo")
        put(_img(m["normal"]).resize((t, t), Image.Resampling.BOX), 1, row, f"{name} normal")
        put(_img(m["rough"]).resize((t, t), Image.Resampling.BOX), 2, row, f"{name} roughness")
        put(_img(_stretch(m["height"])).resize((t, t), Image.Resampling.BOX), 3, row,
            f"{name} height (own range)")
    put(_img(raking(ref["normal"])).resize((t, t), Image.Resampling.BOX), 0, 2, "reference, raking light")
    put(_img(raking(rec["normal"])).resize((t, t), Image.Resampling.BOX), 1, 2, "recipe, raking light")
    put(histogram_panel(ref["rough"], rec["rough"], lo, hi, t), 2, 2, "roughness histogram")
    x0, y0 = int(crop[0] * size), int(crop[1] * size)

    def cut(a):
        a = np.roll(a, (-y0, -x0), axis=(0, 1))   # wraps, so any point works
        return _img(a[:t, :t])

    put(cut(ref["albedo"]), 0, 3, f"reference albedo 1:1 at ({x0}, {y0}) of {size}")
    put(cut(rec["albedo"]), 1, 3, "recipe albedo 1:1")
    put(cut(ref["rough"]), 2, 3, "reference roughness 1:1")
    put(cut(rec["rough"]), 3, 3, "recipe roughness 1:1")
    d.text((3 * t + 4, 2 * (t + lab) + 3), title, fill=(220, 220, 220))
    return sheet


def to_size(maps: dict, size: int) -> dict:
    return {k: AR.box(v, size) if v.shape[0] != size else v for k, v in maps.items()}


def _unit_maps(m: dict) -> dict:
    """The maps of render_recipe as realism.compare takes them (normals as unit vectors)."""
    n = m["normal"] * 2.0 - 1.0
    return {"normal": n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6), "rough": m["rough"], "height": m["height"]}


def _compare_single_image(recipe: pathlib.Path, ref_img: pathlib.Path, out: pathlib.Path,
                          size: int, t: int, crop_arg: str, as_json: bool,
                          style_spec: str | None = None, supersample: int = 2) -> int:
    from patina import style as ST
    from patina.preview import analyze as AN
    from patina.preview import realism as RL

    ref_native = AN.load_rgb(ref_img)
    ref_h, ref_w = ref_native.shape[:2]
    nyquist = min(ref_h, ref_w) // 2
    ref_rgb = AN._square_resize(ref_native, size)
    rec_maps, notes = render_recipe(recipe, size, supersample)
    rec_rgb = rec_maps["albedo"]

    ref_lum, rec_lum = AN.luminance(ref_rgb), AN.luminance(rec_rgb)
    ref_sat, rec_sat = AN.saturation(ref_rgb), AN.saturation(rec_rgb)
    ref_ed, rec_ed = AN.sobel_mag(ref_lum), AN.sobel_mag(rec_lum)
    ref_b, rec_b = AN.fft_bands(ref_lum), AN.fft_bands(rec_lum)
    ref_pal, _ = AN.extract_palette(ref_rgb, k=6)
    rec_pal, _ = AN.extract_palette(rec_rgb, k=6)

    w1_lum = AR.w1(ref_lum, rec_lum)
    w1_sat = AR.w1(ref_sat, rec_sat)
    edge_ratio = float(rec_ed.mean()) / max(float(ref_ed.mean()), 1e-6)

    # Check high-frequency normal micro-relief so smooth/plastic faces are caught automatically
    ref_micro = float(AN.sobel_mag(ref_lum - AN._blur3(ref_lum, passes=3)).mean())
    unit = _unit_maps(rec_maps)
    normal_hp_std = ST.fine_relief(unit["normal"])

    flags: list[str] = []
    if w1_lum > AR.FLAG["w1"]:
        flags.append(f"lum W1 ({w1_lum:.4f})")
    if w1_sat > AR.FLAG["w1"]:
        flags.append(f"sat W1 ({w1_sat:.4f})")
    # Flag blurry/airbrushed recipes (< 0.85x); only cap upper edge density when ref is already high-res.
    if edge_ratio < 0.85 or (min(ref_h, ref_w) >= size and edge_ratio > 1.6):
        flags.append(f"edge density ratio ({edge_ratio:.2f})")
    if ref_micro > 0.008 and normal_hp_std < 0.035:
        flags.append(f"flat/plastic normal micro-relief (hp_std={normal_hp_std:.3f}; add scan(...) or fine height grain)")
    for rb, cb in zip(ref_b, rec_b):
        lo, hi = rb["band"]
        if hi > nyquist:
            continue  # reference is too low-res to have real detail above Nyquist
        bad = []
        if AR._ratio_bad(cb["amp"], rb["amp"], AR.FLAG["amp_ratio"]):
            bad.append("amplitude")
        if rb["share_of_var"] >= AR.FLAG["band_min_var"]:
            for ax in ("V", "H", "D"):
                if abs(rb[ax] - cb[ax]) > AR.FLAG["share"]:
                    bad.append(ax)
        if bad:
            flags.append(f"lum band {lo}-{hi}: {', '.join(bad)}")

    real = RL.compare(ref_native, rec_rgb, height=rec_maps["height"], depth=rec_maps["depth"],
                      tile_size=rec_maps["tile_size"], maps=unit)
    lab = 18
    sheet = Image.new("RGB", (4 * t, 3 * (t + lab)), (24, 24, 26))
    d = ImageDraw.Draw(sheet)

    def put(im: Image.Image, col: int, row: int, text: str):
        if im.size != (t, t):
            im = im.resize((t, t), Image.Resampling.BOX)
        sheet.paste(im, (col * t, row * (t + lab) + lab))
        d.text((col * t + 4, row * (t + lab) + 3), text, fill=(220, 220, 220))

    diff = np.abs(ref_rgb - rec_rgb).mean(axis=2)
    diff_vis = np.clip(diff / max(float(np.percentile(diff, 98)), 0.05), 0.0, 1.0)
    lit = raking(rec_maps["normal"])
    put(_img(ref_rgb), 0, 0, f"reference: {ref_img.name}")
    put(_img(rec_rgb), 1, 0, f"recipe albedo: {recipe.name}")
    put(_img(lit), 2, 0, "recipe raking light")
    put(_img(diff_vis), 3, 0, f"abs diff (mean {diff.mean():.3f})")

    if crop_arg == "0.25,0.6":
        cx, cy, _ = AN.pick_detail_crops(ref_rgb, crop_px=min(t, size), count=1)[0]
    else:
        fx, fy = (float(v) for v in crop_arg.split(","))
        cx, cy = int(fx * size), int(fy * size)

    def cut(a, sz):
        r = np.roll(a, (-cy, -cx), axis=(0, 1))
        return _img(r[:sz, :sz])

    put(cut(ref_rgb, min(t, size)), 0, 1, f"reference 1:1 ({cx},{cy})")
    put(cut(rec_rgb, min(t, size)), 1, 1, "recipe albedo 1:1")
    z = max(min(t // 2, size // 2), 64)
    put(cut(ref_rgb, z).resize((t, t), Image.Resampling.NEAREST), 2, 1, "reference 2x zoom")
    put(cut(rec_rgb, z).resize((t, t), Image.Resampling.NEAREST), 3, 1, "recipe albedo 2x zoom")

    e_hi = max(float(np.percentile(ref_ed, 98)), 1e-4)
    put(_img(np.clip(ref_ed / e_hi, 0, 1)), 0, 2, "reference Sobel edges")
    put(_img(np.clip(rec_ed / e_hi, 0, 1)), 1, 2, f"recipe Sobel edges (ratio {edge_ratio:.2f}x)")

    pal_im = Image.new("RGB", (t, t), (28, 28, 32))
    pd = ImageDraw.Draw(pal_im)
    pd.text((10, 8), "Top: reference palette | Bottom: recipe palette", fill=(220, 220, 220))
    for row_i, pal in enumerate((ref_pal, rec_pal)):
        y0 = 36 + row_i * (t // 2 - 20)
        x_cur = 10
        bar_w = t - 20
        for e in pal:
            w_seg = max(2, int(round(bar_w * e["share_pct"] / 100.0)))
            col = tuple(int(round(v * 255)) for v in e["rgb"])
            pd.rectangle([x_cur, y0, min(x_cur + w_seg, t - 10), y0 + 50], fill=col)
            x_cur += w_seg
        yt = y0 + 58
        for idx, e in enumerate(pal[:6]):
            col_i = idx % 2
            row_t = idx // 2
            pd.text((12 + col_i * (t // 2 - 10), yt + row_t * 18),
                    f"{e['hex']} ({e['share_pct']:4.1f}%)", fill=(220, 220, 220))
    put(pal_im, 2, 2, "dominant palettes (k=6)")
    lo, hi = np.percentile(ref_lum, (0.5, 99.5))
    put(histogram_panel(ref_lum, rec_lum, float(lo), float(hi), t, label="luminance"), 3, 2, "luminance histogram")

    style_chk = None
    try:
        st_path = ST.resolve_style_path(style_spec, start_dir=recipe.parent)
        if st_path is not None:
            st_data, _ = ST.load_style(st_path)
            st_maps = {
                "albedo": rec_maps["albedo"],
                "roughness": rec_maps["rough"],
                "metallic": rec_maps.get("metallic", np.zeros((size, size), np.float32)),
                "normal": unit["normal"],
            }
            style_chk = ST.check_maps_against_style(st_maps, st_data, albedo_is_srgb=True)
            for fl in style_chk["flags"]:
                flags.append(f"style({style_chk['style_id']}): {fl}")
    except FileNotFoundError:
        if style_spec:
            raise

    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    rep = {
        "mode": "single_image", "w1_lum": round(w1_lum, 4), "w1_sat": round(w1_sat, 4),
        "edge_ratio": round(edge_ratio, 3), "ref_palette": ref_pal, "rec_palette": rec_pal,
        "ref_bands": ref_b, "rec_bands": rec_b, "flags": flags, "sheet": str(out), "realism": real,
    }
    if style_chk is not None:
        rep["style_check"] = style_chk
    if as_json:
        print(json.dumps(rep, indent=1))
    else:
        for n in notes:
            print(n, file=sys.stderr)
        print(f"== {recipe.name} against {ref_img.name} (single-image mode, {size} px)")
        print(f"  W1 lum {w1_lum:.4f}  |  W1 sat {w1_sat:.4f}  |  edge density ratio {edge_ratio:.2f}x")
        print("  ref palette: " + "  ".join(f"{e['hex']}({e['share_pct']:.0f}%)" for e in ref_pal))
        print("  rec palette: " + "  ".join(f"{e['hex']}({e['share_pct']:.0f}%)" for e in rec_pal))
        if style_chk is not None:
            print(f"  style '{style_chk['style_name']}': {'PASS' if style_chk['ok'] else str(len(style_chk['flags'])) + ' flag(s)'}")
        print(f"FLAGS ({len(flags)}): " + ("; ".join(flags) if flags else "none"))
        print(RL.text(real))
        print(f"wrote {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(allow_abbrev=False, description=__doc__.split("\n\n")[0])
    ap.add_argument("recipe", type=pathlib.Path)
    ap.add_argument("ref", type=pathlib.Path)
    ap.add_argument("-o", "--out", type=pathlib.Path)
    ap.add_argument("--size", type=int, default=1024, help="render size of the recipe (and of the 1:1 crops)")
    ap.add_argument("--supersample", type=int, choices=(1, 2, 4, 8), default=2, help="render the recipe at this many times the size "
                                                                                       "and shrink it, as an export does")
    ap.add_argument("--tile", type=int, default=512, help="panel size in the sheet")
    ap.add_argument("--crop", default="0.25,0.6", help="top-left of the 1:1 crops, tile fractions x,y")
    ap.add_argument("--style", default=None, help="optional project style name or patina.style.json path")
    ap.add_argument("--json", action="store_true", help="print the measures of both sides as JSON")
    a = ap.parse_args()
    os.environ.setdefault("PATINA_DEVICE", "cpu")
    out = a.out or ROOT / "out" / "compare" / f"{a.recipe.stem}--{a.ref.stem}.png"
    if a.ref.is_file():
        return _compare_single_image(a.recipe, a.ref, out, a.size, a.tile, a.crop, a.json, a.style, a.supersample)
    ref_maps = AR.load_set(a.ref)
    rec_maps, notes = render_recipe(a.recipe, a.size, a.supersample)
    ref_m = AR.measure(ref_maps)
    rec_m = AR.measure(rec_maps)
    text, flags = AR.report(ref_m, rec_m, names=("reference", "recipe"))
    from patina.preview import realism as RL
    scan = RL.folder_maps(a.ref)
    real = RL.compare(scan["albedo"], rec_maps["albedo"], height=rec_maps["height"], depth=rec_maps["depth"], tile_size=rec_maps["tile_size"],
                      maps=_unit_maps(rec_maps), ref_maps=scan)
    lo, hi = ref_m["rough"]["hist_range"]
    crop = tuple(float(v) for v in a.crop.split(","))
    sheet = build_sheet(to_size(ref_maps, a.size), rec_maps, a.size, a.tile, crop,
                        f"top: {a.ref.name}  below: {a.recipe.name}", lo, hi)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    if a.json:
        print(json.dumps({"reference": AR.summary(ref_m), "recipe": AR.summary(rec_m), "flags": flags, "realism": real}, indent=1))
    else:
        for n in notes:
            print(n, file=sys.stderr)
        print(f"== {a.recipe.name} against {a.ref.name} (measured at {AR.SIZE})")
        print(text)
        print(RL.text(real))
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
