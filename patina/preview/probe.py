"""Local spot & cross-section microscope (`patina probe`): zooms 4x-8x into specific features
(weld seams, rivets, cracks, mortar joints, rust halos, paint flakes) with high-pass enhancement,
1D cross-section profiles (luminance, saturation, RGB colour strip), feature-width estimates,
and along-line rhythm detection.

Pure numpy + Pillow. Works on .png, .jpg, .tga, and DX10/BCn .dds files via ``analyze.load_rgb``.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from patina.preview import analyze as AN


def _high_pass(patch: np.ndarray) -> np.ndarray:
    """Strip slow colour/lighting wash and stretch local micro-structure to [0, 1]."""
    g = AN.luminance(patch)
    blur = AN._blur3(g, passes=6)
    hp = g - blur
    s = max(float(np.percentile(np.abs(hp), 98)), 1e-4)
    return np.clip(0.5 + 0.48 * (hp / s), 0.0, 1.0).astype(np.float32)


def _dominant_cross_axis(patch: np.ndarray) -> str:
    """Choose whether to slice 'vertical' (across a horizontal line) or 'horizontal' (across a vertical line)."""
    g = AN._blur3(AN.luminance(patch), passes=2)
    gx, gy = AN.sobel_xy(g)
    # Strong horizontal line -> large |gy| -> slice vertically (top-to-bottom) across it
    return "vertical" if float(np.abs(gy).mean()) >= float(np.abs(gx).mean()) else "horizontal"


def _along_line_rhythm(patch: np.ndarray, cross_axis: str) -> dict:
    """Detect periodic micro-features along a line (e.g., weld ripples, rivets, stitches)."""
    g = AN.luminance(patch)
    n = min(g.shape[0], g.shape[1])
    if n < 24:
        return {"detected": False, "period_px": None, "strength": 0.0}
    # Take the central 30% band along the line direction
    c0, c1 = int(n * 0.35), max(int(n * 0.65), int(n * 0.35) + 2)
    if cross_axis == "vertical":
        # Horizontal line: measure rhythm along X
        sig = g[c0:c1, :].mean(axis=0).astype(np.float64)
    else:
        # Vertical line: measure rhythm along Y
        sig = g[:, c0:c1].mean(axis=1).astype(np.float64)
    sig -= sig.mean()
    if float(np.std(sig)) < 1e-4:
        return {"detected": False, "period_px": None, "strength": 0.0}
    spec = np.abs(np.fft.rfft(sig)) ** 2
    max_k = min(spec.size - 2, n // 4)
    if max_k < 4:
        return {"detected": False, "period_px": None, "strength": 0.0}
    best_k, best_prom = None, 0.0
    for k in range(3, max_k + 1):
        lo, hi = max(1, k - 2), min(spec.size, k + 3)
        neigh = np.concatenate([spec[lo:k], spec[k + 1:hi]])
        bg = float(np.median(neigh)) + 1e-12
        prom = float(spec[k]) / bg
        if prom > 8.0 and prom > best_prom:
            best_prom = prom
            best_k = k
    if best_k is None:
        return {"detected": False, "period_px": None, "strength": 0.0}
    return {
        "detected": True,
        "period_px": round(float(len(sig)) / float(best_k), 1),
        "strength": round(best_prom, 1),
    }


def _extract_profile(patch: np.ndarray, cross_axis: str, tile_w: int, tile_h: int) -> dict:
    """Compute 1D cross-section RGB strip, luminance/saturation curves, and feature FWHM width."""
    h, w = patch.shape[:2]
    # Average across central 40% along the feature to suppress single-pixel noise
    if cross_axis == "vertical":
        c0, c1 = int(w * 0.30), max(int(w * 0.70), int(w * 0.30) + 1)
        rgb_line = patch[:, c0:c1, :].mean(axis=1)
        tile_span = tile_h
    else:
        c0, c1 = int(h * 0.30), max(int(h * 0.70), int(h * 0.30) + 1)
        rgb_line = patch[c0:c1, :, :].mean(axis=0)
        tile_span = tile_w

    lum_line = (0.2126 * rgb_line[:, 0] + 0.7152 * rgb_line[:, 1] + 0.0722 * rgb_line[:, 2]).astype(np.float32)
    mx = rgb_line.max(axis=1)
    mn = rgb_line.min(axis=1)
    sat_line = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0).astype(np.float32)

    # Estimate main feature width (deviation from border baseline > 50% of peak deviation)
    n = len(lum_line)
    edge_n = max(2, n // 8)
    baseline = 0.5 * (float(lum_line[:edge_n].mean()) + float(lum_line[-edge_n:].mean()))
    dev = np.abs(lum_line - baseline)
    peak_dev = float(dev.max())
    if peak_dev > 0.03:
        above = np.where(dev >= 0.5 * peak_dev)[0]
        width_px = int(above[-1] - above[0] + 1) if above.size else 0
    else:
        width_px = 0

    mid_idx = int(np.argmax(dev)) if peak_dev > 0.01 else n // 2
    border_col = 0.5 * (rgb_line[:edge_n].mean(axis=0) + rgb_line[-edge_n:].mean(axis=0))
    center_col = rgb_line[mid_idx]
    polarity = "brighter" if float(lum_line[mid_idx]) >= baseline else "darker"

    return {
        "cross_axis": cross_axis,
        "rgb_line": rgb_line,
        "lum_line": lum_line,
        "sat_line": sat_line,
        "width_px": width_px,
        "width_frac": round(width_px / max(tile_span, 1), 4),
        "lum_min": round(float(lum_line.min()), 3),
        "lum_max": round(float(lum_line.max()), 3),
        "sat_max": round(float(sat_line.max()), 3),
        "border_hex": AN.hex_of(border_col),
        "feature_hex": AN.hex_of(center_col),
        "polarity": polarity,
    }


def _pick_auto_spots(rgb: np.ndarray, crop_px: int) -> list[tuple[str, int, int]]:
    """Pick 4 distinct feature archetypes (seam, stain/accent, dark crevice/pit, bright flake/highlight)."""
    h, w = rgb.shape[:2]
    sz = min(crop_px, h, w)
    lum = AN.luminance(rgb)
    sat = AN.saturation(rgb)
    lum_blur = AN._blur3(lum, passes=4)
    ed_macro = AN.sobel_mag(lum_blur)

    maps = [
        ("Seam / Line", ed_macro),
        ("Stain / Accent", sat * (0.25 + 0.75 * lum)),
        ("Dark Pit / Crevice", np.maximum(lum_blur - lum, 0.0)),
        ("Bright Flake / Edge", np.maximum(lum - lum_blur, 0.0)),
    ]

    chosen: list[tuple[str, int, int]] = []
    step = max(sz // 4, 4)
    for label, smap in maps:
        ii = np.pad(smap.astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        cands = []
        for y in range(0, max(1, h - sz + 1), step):
            for x in range(0, max(1, w - sz + 1), step):
                y1, x1 = min(y + sz, h), min(x + sz, w)
                s = ii[y1, x1] - ii[y, x1] - ii[y1, x] + ii[y, x]
                cands.append((float(s), x, y))
        cands.sort(reverse=True)
        picked = None
        for _s, x, y in cands:
            if all(abs(x - cx) >= sz * 0.7 or abs(y - cy) >= sz * 0.7 for _, cx, cy in chosen):
                picked = (x, y)
                break
        if picked is None and cands:
            picked = (cands[0][1], cands[0][2])
        if picked is None:
            picked = (0, 0)
        chosen.append((label, picked[0], picked[1]))
    return chosen


def _parse_coord(v: float, dim: int) -> int:
    """Interpret 0..1 as normalized tile fraction, >1 as pixel coordinate."""
    return int(round(v * dim)) if 0.0 <= v <= 1.0 else int(round(v))


def probe_image(
    path: str | Path,
    *,
    spots: list[tuple[float, float]] | None = None,
    line: tuple[float, float, float, float] | None = None,
    crop_px: int = 96,
) -> tuple[dict, list[dict]]:
    """Probe a reference image (auto 4-archetype mode, targeted --at spots, or --line)."""
    p = Path(path)
    rgb = AN.load_rgb(p)
    h, w = rgb.shape[:2]
    sz = min(max(crop_px, 32), h, w)

    targets: list[tuple[str, int, int, str | None]] = []
    if line is not None:
        x0, y0 = _parse_coord(line[0], w), _parse_coord(line[1], h)
        x1, y1 = _parse_coord(line[2], w), _parse_coord(line[3], h)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        span = max(int(math.hypot(x1 - x0, y1 - y0)), 32)
        sz = min(max(span, sz), h, w)
        x = max(0, min(w - sz, cx - sz // 2))
        y = max(0, min(h - sz, cy - sz // 2))
        axis = "vertical" if abs(y1 - y0) >= abs(x1 - x0) else "horizontal"
        targets.append(("Line Probe", x, y, axis))
    elif spots:
        for idx, (fx, fy) in enumerate(spots[:4]):
            cx, cy = _parse_coord(fx, w), _parse_coord(fy, h)
            x = max(0, min(w - sz, cx - sz // 2))
            y = max(0, min(h - sz, cy - sz // 2))
            targets.append((f"Spot #{idx + 1}", x, y, None))
    else:
        for label, x, y in _pick_auto_spots(rgb, sz):
            targets.append((label, x, y, None))

    probe_entries: list[dict] = []
    viz_entries: list[dict] = []
    for label, x, y, forced_axis in targets:
        patch = rgb[y:y + sz, x:x + sz]
        axis = forced_axis or _dominant_cross_axis(patch)
        prof = _extract_profile(patch, axis, w, h)
        rhythm = _along_line_rhythm(patch, axis)
        hp = _high_pass(patch)
        probe_entries.append({
            "label": label,
            "x": x, "y": y, "size": sz,
            "frac_center": [round((x + sz * 0.5) / w, 3), round((y + sz * 0.5) / h, 3)],
            "cross_axis": axis,
            "width_px": prof["width_px"],
            "width_frac": prof["width_frac"],
            "border_hex": prof["border_hex"],
            "feature_hex": prof["feature_hex"],
            "polarity": prof["polarity"],
            "lum_range": [prof["lum_min"], prof["lum_max"]],
            "sat_max": prof["sat_max"],
            "rhythm": rhythm,
        })
        viz_entries.append({
            "label": label,
            "patch": patch,
            "hp": hp,
            "profile": prof,
            "rhythm": rhythm,
            "x": x, "y": y, "size": sz,
        })

    report = {
        "file": str(p),
        "size": [w, h],
        "probes": probe_entries,
    }
    return report, viz_entries


def build_probe_sheet(report: dict, viz_entries: list[dict], panel_px: int = 320) -> Image.Image:
    """Build a N-column x 3-row microscope probe sheet:
      Row 1: 4x-8x zoomed microscope crop + cross-section axis line + scale bar
      Row 2: High-pass contrast-enhanced micro-structure view
      Row 3: 1D Cross-section RGB strip + luminance/saturation profile + measurements
    """
    cols = max(1, len(viz_entries))
    gap = 8
    lab = 20
    W = cols * panel_px + (cols + 1) * gap
    H = 3 * (panel_px + lab) + 4 * gap
    sheet = Image.new("RGB", (W, H), (22, 22, 25))
    d = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=12)

    def to_pil(a: np.ndarray) -> Image.Image:
        u8 = np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(u8, "RGB" if a.ndim == 3 else "L").convert("RGB")

    def put(col: int, row: int, title: str, im: Image.Image):
        x = gap + col * (panel_px + gap)
        y = gap + row * (panel_px + lab + gap)
        d.text((x + 2, y + 3), title, fill=(225, 225, 225), font=font)
        if im.size != (panel_px, panel_px):
            im = im.resize((panel_px, panel_px), Image.Resampling.NEAREST)
        sheet.paste(im, (x, y + lab))

    tw, th = report["size"]
    for col, entry in enumerate(viz_entries):
        sz = entry["size"]
        axis = entry["profile"]["cross_axis"]
        # Row 1: zoomed microscope crop with cross-section guide
        zoom = to_pil(entry["patch"]).resize((panel_px, panel_px), Image.Resampling.NEAREST)
        zd = ImageDraw.Draw(zoom)
        mid = panel_px // 2
        if axis == "vertical":
            zd.line([(mid, 0), (mid, panel_px)], fill=(90, 240, 255), width=1)
        else:
            zd.line([(0, mid), (panel_px, mid)], fill=(90, 240, 255), width=1)
        # Scale bar at bottom-left (25% of crop width)
        bar_w = panel_px // 4
        zd.rectangle([8, panel_px - 22, 8 + bar_w, panel_px - 18], fill=(255, 230, 80))
        zd.text((8, panel_px - 36), f"{sz // 4}px ({(sz / 4) / max(tw, 1):.3f} tile)",
                fill=(255, 230, 80), font=font)
        put(col, 0, f"{entry['label']} ({sz}px @ {entry['x']},{entry['y']})", zoom)

        # Row 2: high-pass micro-structure view
        hp_im = to_pil(entry["hp"]).resize((panel_px, panel_px), Image.Resampling.NEAREST)
        put(col, 1, "High-pass micro-structure", hp_im)

        # Row 3: 1D cross-section profile + RGB strip + measurements
        prof = entry["profile"]
        p_im = Image.new("RGB", (panel_px, panel_px), (28, 28, 32))
        pd = ImageDraw.Draw(p_im)
        pad = 16
        rgb_line = prof["rgb_line"]
        n = len(rgb_line)
        plot_w = panel_px - 2 * pad
        # Top RGB colour strip across the feature
        strip_y0, strip_y1 = 10, 42
        for i in range(plot_w):
            src_i = min(n - 1, int(i * n / plot_w))
            c = tuple(int(round(v * 255)) for v in rgb_line[src_i])
            pd.line([(pad + i, strip_y0), (pad + i, strip_y1)], fill=c)
        pd.rectangle([pad, strip_y0, pad + plot_w, strip_y1], outline=(110, 110, 120))

        # Luminance (white) + Saturation (orange) curves
        gy0, gy1 = 54, panel_px - 110
        gh = gy1 - gy0
        pd.rectangle([pad, gy0, pad + plot_w, gy1], outline=(70, 70, 80))
        lum_pts = [(pad + i * plot_w / max(n - 1, 1), gy1 - float(v) * gh) for i, v in enumerate(prof["lum_line"])]
        sat_pts = [(pad + i * plot_w / max(n - 1, 1), gy1 - float(v) * gh) for i, v in enumerate(prof["sat_line"])]
        if len(lum_pts) >= 2:
            pd.line(lum_pts, fill=(235, 235, 235), width=2)
            pd.line(sat_pts, fill=(250, 175, 65), width=2)

        # Text summary under the plot
        ty = gy1 + 8
        pd.text((pad, ty), f"Cross ({axis}): lum {prof['lum_min']:.2f}..{prof['lum_max']:.2f} (W), sat<={prof['sat_max']:.2f} (O)",
                fill=(215, 215, 215), font=font)
        ty += 18
        pd.text((pad, ty), f"Width: {prof['width_px']}px ({prof['width_frac']:.4f} tile) [{prof['polarity']}]",
                fill=(130, 235, 255), font=font)
        ty += 18
        pd.text((pad, ty), f"Border {prof['border_hex']}  ->  Feature {prof['feature_hex']}",
                fill=(235, 220, 140), font=font)
        ty += 18
        rhy = entry["rhythm"]
        rtxt = f"Along-line rhythm: every {rhy['period_px']}px (str {rhy['strength']})" if rhy["detected"] else "Along-line rhythm: none / irregular"
        pd.text((pad, ty), rtxt, fill=(175, 235, 175) if rhy["detected"] else (165, 165, 175), font=font)
        put(col, 2, "Cross-section profile & widths", p_im)

    return sheet


def format_probe_report(report: dict) -> str:
    lines = [f"== Spot Microscope Probe: {Path(report['file']).name} ({report['size'][0]}x{report['size'][1]})"]
    for pr in report["probes"]:
        rhy = pr["rhythm"]
        rtxt = f"rhythm every {rhy['period_px']}px (str {rhy['strength']})" if rhy["detected"] else "no periodic rhythm"
        lines.append(
            f"  [{pr['label']}] @ ({pr['x']},{pr['y']}) frac={pr['frac_center']} ({pr['size']}px, cross={pr['cross_axis']}): "
            f"width={pr['width_px']}px ({pr['width_frac']:.4f} tile, {pr['polarity']}), "
            f"{pr['border_hex']} -> {pr['feature_hex']}, lum {pr['lum_range'][0]:.2f}..{pr['lum_range'][1]:.2f}, "
            f"sat_max={pr['sat_max']:.2f}, {rtxt}"
        )
    return "\n".join(lines)
