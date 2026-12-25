"""Reference texture deconstructor: turns any single image (photo, game texture, scan albedo)
into a visual breakdown sheet (2x-zoomed detail crops, 2x2 tile check, Sobel edges, palette map)
and a structured numerical blueprint (exact k-means hex palette, FFT repeating grid count,
multi-band V/H/D anisotropy, seam score, and nearest local base scans).

Pure numpy + Pillow (zero extra dependencies). Used by ``patina analyze`` and single-image mode
in ``scripts/compare_reference.py``.
"""

from __future__ import annotations

import io
import math
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BANDS = ((1, 4), (4, 16), (16, 64), (64, 256), (256, 512))
PCTS = (1, 5, 25, 50, 75, 95, 99)


def _open_image(path: str | Path) -> Image.Image:
    """Open any Pillow-readable image, falling back to ffmpeg for DX10/GLI1/BCn .dds files."""
    p = Path(path)
    try:
        return Image.open(p).convert("RGB")
    except Exception:
        if p.suffix.lower() != ".dds" or not shutil.which("ffmpeg"):
            raise
        raw = p.read_bytes()
        # NVIDIA Remix / GLI sometimes writes 'GLI1' instead of 'DX10' with GLI format enums
        # (e.g. GLI 85 = BC1/DXT1 -> DXGI 72 BC1_UNORM_SRGB). Rewrite to standard DX10 temp file.
        if len(raw) >= 148 and raw[:4] == b"DDS " and raw[84:88] == b"GLI1":
            gli_fmt = struct.unpack_from("<I", raw, 128)[0]
            gli_to_dxgi = {85: 72, 86: 72, 87: 75, 88: 75, 89: 78, 90: 78, 93: 99, 94: 98}
            dxgi = gli_to_dxgi.get(gli_fmt, gli_fmt)
            patched = raw[:84] + b"DX10" + raw[88:128] + struct.pack("<I", dxgi) + raw[132:]
            with tempfile.NamedTemporaryFile(suffix=".dds") as tf:
                tf.write(patched)
                tf.flush()
                proc = subprocess.run(
                    ["ffmpeg", "-v", "error", "-i", tf.name, "-f", "image2pipe", "-vcodec", "png", "-"],
                    capture_output=True, check=True,
                )
        else:
            proc = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(p), "-f", "image2pipe", "-vcodec", "png", "-"],
                capture_output=True, check=True,
            )
        return Image.open(io.BytesIO(proc.stdout)).convert("RGB")


def load_rgb(path: str | Path, max_size: int = 2048) -> np.ndarray:
    """Load any image (including DX10/BCn .dds via ffmpeg fallback) as float32 sRGB (H, W, 3) in [0, 1]."""
    im = _open_image(path)
    if max(im.size) > max_size:
        scale = max_size / max(im.size)
        im = im.resize((max(1, int(round(im.width * scale))), max(1, int(round(im.height * scale)))),
                       Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def _square_resize(a: np.ndarray, size: int = 512) -> np.ndarray:
    if a.shape[0] == size and a.shape[1] == size:
        return a.astype(np.float32, copy=False)
    im = Image.fromarray(np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8), "RGB")
    im = im.resize((size, size), Image.Resampling.BOX if min(a.shape[:2]) >= size else Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def luminance(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


def saturation(rgb: np.ndarray) -> np.ndarray:
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    return np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0).astype(np.float32)


def _blur3(a: np.ndarray, passes: int = 2) -> np.ndarray:
    """Fast wrapped 3x3 binomial blur (pure numpy, no scipy dependency)."""
    out = a.astype(np.float32, copy=True)
    for _ in range(passes):
        out = (
            np.roll(out, -1, 0) + 2.0 * out + np.roll(out, 1, 0)
        ) * 0.25
        out = (
            np.roll(out, -1, 1) + 2.0 * out + np.roll(out, 1, 1)
        ) * 0.25
    return out


def sobel_xy(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Wrapped Sobel (gx, gy) derivatives normalized by 4.0."""
    g = gray.astype(np.float32)
    gx = (
        np.roll(np.roll(g, -1, 1), -1, 0) + 2.0 * np.roll(g, -1, 1) + np.roll(np.roll(g, -1, 1), 1, 0)
        - np.roll(np.roll(g, 1, 1), -1, 0) - 2.0 * np.roll(g, 1, 1) - np.roll(np.roll(g, 1, 1), 1, 0)
    ) * 0.25
    gy = (
        np.roll(np.roll(g, -1, 0), -1, 1) + 2.0 * np.roll(g, -1, 0) + np.roll(np.roll(g, -1, 0), 1, 1)
        - np.roll(np.roll(g, 1, 0), -1, 1) - 2.0 * np.roll(g, 1, 0) - np.roll(np.roll(g, 1, 0), 1, 1)
    ) * 0.25
    return gx, gy


def sobel_mag(gray: np.ndarray) -> np.ndarray:
    """Wrapped Sobel gradient magnitude (normalized by 4.0)."""
    gx, gy = sobel_xy(gray)
    return np.hypot(gx, gy).astype(np.float32)


def extract_structure(gray: np.ndarray, grid: dict) -> tuple[dict, np.ndarray]:
    """General-purpose oriented line, shape & macro/micro surface breakdown (RGB viz + metrics).

    Separates:
      - Cyan    (0, 1, 1): horizontal structural lines (bed joints, horizontal planks, seams)
      - Magenta (1, 0, 1): vertical structural lines (head joints, vertical panels/planks)
      - Yellow  (1, 0.85, 0.2): diagonal / curved / organic lines (cracks, rock facets, grain)
      - Dim gray background: high-frequency surface micro-grain
    """
    sq = _square_resize(np.repeat(gray[..., None], 3, axis=-1), 512)[..., 0]
    g_macro = _blur3(sq, passes=3)
    g_micro = sq - g_macro
    gx, gy = sobel_xy(g_macro)
    ax = np.abs(gx)
    ay = np.abs(gy)
    diag = np.minimum(ax, ay) * 1.4
    horiz = np.maximum(ay - 0.55 * ax, 0.0)
    vert = np.maximum(ax - 0.55 * ay, 0.0)
    ed_macro = np.hypot(gx, gy)
    ed_micro = sobel_mag(g_micro)

    # Normalize oriented channels together so relative H / V / D strength is preserved visually
    scale = max(float(np.percentile(ed_macro, 98)), 1e-4)
    h_vis = np.clip(horiz / scale, 0.0, 1.0)
    v_vis = np.clip(vert / scale, 0.0, 1.0)
    d_vis = np.clip(diag / scale, 0.0, 1.0)
    m_scale = max(float(np.percentile(ed_micro, 98)), 1e-4)
    m_vis = np.clip(ed_micro / m_scale, 0.0, 1.0) * 0.28

    vis = np.zeros((512, 512, 3), dtype=np.float32)
    vis[..., 0] = np.clip(m_vis + v_vis * 0.95 + d_vis * 0.95, 0.0, 1.0)
    vis[..., 1] = np.clip(m_vis + h_vis * 0.95 + d_vis * 0.80, 0.0, 1.0)
    vis[..., 2] = np.clip(m_vis + h_vis * 0.95 + v_vis * 0.95 + d_vis * 0.15, 0.0, 1.0)

    e_h = float(horiz.mean())
    e_v = float(vert.mean())
    e_d = float(diag.mean())
    e_tot = e_h + e_v + e_d + 1e-8
    axis_share = (e_h + e_v) / e_tot
    if axis_share > 0.62:
        line_style = "rectilinear / grid-like"
    elif axis_share > 0.44:
        line_style = "mixed (seams + organic shapes)"
    else:
        line_style = "organic / curved / irregular"

    if e_h > e_v * 1.35:
        orientation = "horizontal-dominant"
    elif e_v > e_h * 1.35:
        orientation = "vertical-dominant"
    else:
        orientation = "balanced H/V"

    macro_mean = float(ed_macro.mean())
    micro_mean = float(ed_micro.mean())
    cx, cy = grid.get("count_x"), grid.get("count_y")
    unit_aspect = None
    unit_shape = None
    if cx and cy:
        unit_aspect = round(cy / cx, 2)
        if unit_aspect >= 1.35:
            unit_shape = f"{unit_aspect:.2f}:1 wide rectangular"
        elif unit_aspect <= 0.74:
            unit_shape = f"{unit_aspect:.2f}:1 tall vertical"
        else:
            unit_shape = f"{unit_aspect:.2f}:1 square-ish"

    info = {
        "macro_edge": round(macro_mean, 5),
        "micro_grain": round(micro_mean, 5),
        "axis_aligned_share": round(axis_share, 3),
        "line_style": line_style,
        "orientation": orientation,
        "unit_aspect": unit_aspect,
        "unit_shape": unit_shape,
    }
    return info, vis


def hex_of(rgb01: np.ndarray) -> str:
    c = np.clip(np.round(rgb01 * 255.0), 0, 255).astype(int)
    return f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"


# --------------------------------------------------------------------------- k-means palette


def extract_palette(rgb: np.ndarray, k: int = 6, iters: int = 18) -> tuple[list[dict], np.ndarray]:
    """Deterministic k-means++ colour palette in sRGB; returns (palette_entries, quantized_rgb)."""
    small = _square_resize(rgb, 256)
    pts = small.reshape(-1, 3).astype(np.float32)
    n = pts.shape[0]
    rng = np.random.default_rng(42)

    # Deterministic k-means++ init (start from median-luminance pixel)
    lum = luminance(small).ravel()
    centers = np.empty((k, 3), dtype=np.float32)
    centers[0] = pts[int(np.argsort(lum)[n // 2])]
    d2 = np.sum((pts - centers[0]) ** 2, axis=1)
    for ci in range(1, k):
        # Pick farthest quantile point deterministically to capture dark/bright accents
        idx = int(np.argmax(d2)) if d2.max() > 1e-8 else int(rng.integers(0, n))
        centers[ci] = pts[idx]
        d2 = np.minimum(d2, np.sum((pts - centers[ci]) ** 2, axis=1))

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        dists = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            m = labels == ci
            if m.any():
                centers[ci] = pts[m].mean(axis=0)

    # Assign full-res (or 512) image for visualization, exact share, and seam-affinity
    sq = _square_resize(rgb, 512)
    fp = sq.reshape(-1, 3)
    fdists = np.sum((fp[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    flab = np.argmin(fdists, axis=1)
    flab2d = flab.reshape(512, 512)
    counts = np.bincount(flab, minlength=k)
    order = np.argsort(-counts)

    # Compute proximity to strong macro structural seams (~1.2% tile width halo)
    ed_macro = sobel_mag(_blur3(luminance(sq), passes=3))
    e_thr = float(np.percentile(ed_macro, 88))
    if e_thr > 1e-5:
        seams = (ed_macro >= e_thr).astype(np.float32)
        near_seam = _blur3(seams, passes=6) > 0.08
        base_near = float(near_seam.mean()) + 1e-6
    else:
        near_seam = np.zeros((512, 512), dtype=bool)
        base_near = 1.0

    yy, xx = np.mgrid[0:512, 0:512]
    xx_n = xx.astype(np.float32) / 512.0
    yy_n = yy.astype(np.float32) / 512.0

    palette = []
    for ci in order:
        share = float(counts[ci]) / float(fp.shape[0])
        if share < 1e-4:
            continue
        col = centers[ci]
        mx, mn = float(col.max()), float(col.min())
        sat = (mx - mn) / mx if mx > 1e-6 else 0.0
        l_val = float(0.2126 * col[0] + 0.7152 * col[1] + 0.0722 * col[2])
        cmask = flab2d == ci
        near_pct = float(near_seam[cmask].mean()) * 100.0 if e_thr > 1e-5 else 0.0
        spread = float(0.5 * (xx_n[cmask].std() + yy_n[cmask].std()))
        if e_thr > 1e-5 and share < 0.25 and near_pct >= 55.0 and (near_pct / 100.0) > base_near * 1.60:
            spatial = "seam-hugging"
        elif share < 0.15 and spread < 0.21:
            spatial = "localized"
        else:
            spatial = "broad"
        palette.append({
            "hex": hex_of(col),
            "rgb": [round(float(x), 4) for x in col],
            "share_pct": round(share * 100.0, 2),
            "lum": round(l_val, 3),
            "sat": round(sat, 3),
            "near_seam_pct": round(near_pct, 1),
            "spatial": spatial,
        })
    quant = centers[flab].reshape(sq.shape)
    return palette, quant


def palette_stops(colors: list[dict]) -> str:
    """material_colors as the colors= list of the palette node: [(start, "#hex"), ...]."""
    total, at, out = sum(c["share_pct"] for c in colors), 0.0, []
    for c in colors:
        out.append(f'({round(at / total, 2):g}, "{c["hex"]}")')
        at += c["share_pct"]
    return "[" + ", ".join(out) + "]"


def material_colors(rgb: np.ndarray, k: int = 5) -> list[dict]:
    """The colours a surface is mixed from, for the palette node: [{"hex", "share_pct"}], largest share first.

    extract_palette groups mostly by brightness, so rust and grey stone of the same brightness end up in one brown. Here two
    colours are apart when their hue is (Oklab, brightness counted a tenth), pixel by pixel, without blurring first."""
    c = np.clip(np.asarray(rgb, np.float64)[..., :3], 0.0, 1.0)
    step = max(1, min(c.shape[:2]) // 256)
    c = c[::step, ::step].reshape(-1, 3)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lms = np.cbrt(lin @ np.array([[0.4122, 0.2119, 0.0883], [0.5363, 0.6807, 0.2817], [0.0515, 0.1074, 0.6300]]))
    lab = lms @ np.array([[0.2105, 1.9780, 0.0259], [0.7936, -2.4286, 0.7828], [-0.0041, 0.4506, -0.8087]]) * [0.1, 1.0, 1.0]
    rng = np.random.default_rng(42)
    centers = lab[rng.integers(len(lab))][None]
    for _ in range(k - 1):
        d = ((lab[:, None] - centers[None]) ** 2).sum(-1).min(1)
        if d.sum() <= 1e-12:
            break
        centers = np.vstack([centers, lab[rng.choice(len(lab), p=d / d.sum())]])
    for _ in range(25):
        near = ((lab[:, None] - centers[None]) ** 2).sum(-1).argmin(1)
        centers = np.stack([lab[near == j].mean(0) if (near == j).any() else centers[j] for j in range(len(centers))])
    share = np.bincount(near, minlength=len(centers)) / len(near)
    return [{"hex": hex_of(c[near == j].mean(0)), "share_pct": round(float(share[j]) * 100.0, 2)} for j in np.argsort(-share) if share[j] > 0]


# --------------------------------------------------------------------------- FFT bands & period detection


def fft_bands(gray: np.ndarray) -> list[dict]:
    sq = _square_resize(np.repeat(gray[..., None], 3, axis=-1), 1024)[..., 0] if gray.shape != (1024, 1024) else gray
    n = sq.shape[0]
    F = np.fft.fft2(sq.astype(np.float64) - sq.mean())
    P = np.abs(F) ** 2 / (sq.size ** 2)
    fy = np.fft.fftfreq(n, 1.0 / n)[:, None]
    fx = np.fft.fftfreq(n, 1.0 / n)[None, :]
    r = np.hypot(fx, fy)
    ang = np.degrees(np.arctan2(np.abs(fy), np.abs(fx)))
    total = float(P.sum())
    out = []
    for lo, hi in BANDS:
        m = (r >= lo) & (r < hi)
        e = float(P[m].sum())
        if e > 0:
            vs = float(P[m & (ang < 20)].sum() / e)
            hs = float(P[m & (ang > 70)].sum() / e)
            dg = float(P[m & (ang > 35) & (ang < 55)].sum() / e)
        else:
            vs = hs = dg = 0.0
        out.append({
            "band": [lo, hi],
            "amp": round(math.sqrt(max(e, 0.0)), 5),
            "share_of_var": round(e / total, 4) if total > 0 else 0.0,
            "V": round(vs, 3),
            "H": round(hs, 3),
            "D": round(dg, 3),
        })
    return out


def _count_fit(rows: np.ndarray, max_count: int) -> tuple[int, float, float]:
    """rows (m, n): wrapping lines across a pattern. (count, fit, wave): the count of units whose length, as a shift, lays the picture on itself:
    fit = match after whole units minus match after half ones (1 = exact), wave = match after a quarter between the two (about 0 for joints,
    0.5 for a plain wave). A joint has two edges, so half and third units match a little too: the longest unit that fits is taken, and
    among its multiples the largest count that fits nearly as well."""
    n = rows.shape[1]
    r = np.fft.irfft((np.abs(np.fft.rfft(rows - rows.mean(1, keepdims=True), axis=1)) ** 2).sum(0), n=n)
    r = np.concatenate([r, r[:1]]) / max(float(r[0]), 1e-30)
    at = lambda k, c: float(np.interp((k * n / c) % n, np.arange(n + 1), r).mean())  # noqa: E731
    fit = {}
    for c in range(2, max_count + 1):
        k = np.arange(c)
        off = at(k + 0.5, c)
        fit[c] = (at(k[1:], c) - off, at(np.concatenate([k + 0.25, k + 0.75]), c) - off)
    top = max(fit, key=lambda c: fit[c][0])
    c = max([top] + [c for c in fit if c % top == 0 and fit[c][0] >= 0.7 * fit[top][0]])
    return c, fit[c][0], fit[c][1] / max(fit[c][0], 1e-9)


def detect_grid_period(gray: np.ndarray, max_count: int = 32) -> dict:
    """Units across and courses down (bricks, tiles, planks), counted by how well the picture fits itself moved by one unit; courses are
    compared one by one, so a running bond does not double the count. None where no count is clear: strength 0..1 says how clear."""
    n = 512
    sq = _square_resize(np.repeat(gray[..., None], 3, axis=-1), n)[..., 0]
    views = [sq.astype(np.float64), sobel_mag(sq).astype(np.float64)]            # the tones, and the edges alone

    def settle(found) -> tuple[int | None, float]:
        (a, fa, wa), (b, fb, wb) = found
        if b < 4 and fb > 0.7 and abs(wb) < 0.05:                   # 2 or 3 of anything: broad patches do that too, but not with thin edges
            return b, round(min(fb, 1.0), 2)
        if a == b and a >= 4:
            sure = (fa + fb) / 2
            return (a if sure >= 0.15 else None), round(float(np.clip(sure, 0, 1)), 2)
        alone = [(f, c) for c, f, w in found if c >= 4 and f >= 0.2 and abs(w) < 0.15]       # one view is enough when it shows thin joints
        return (alone[0][1], round(min(alone[0][0], 1.0), 2)) if len(alone) == 1 else (None, 0.0)

    cy, ry = settle([_count_fit(v.mean(1)[None], max_count) for v in views])
    courses = []
    k = cy or 64                     # courses not found: thin bands, most of which lie inside one course
    for v in views:
        prof = v.mean(1)
        fold = np.interp((np.arange(k)[:, None] + np.arange(64) / 64) * n / k, np.arange(n), prof, period=n).mean(0)
        joint = float(np.argmax(np.abs(fold - np.median(fold)))) / 64 if cy else 0.0      # where the bed joints lie in a course
        at = [((np.arange(np.ceil((i + joint + 0.2) * n / k), (i + joint + 0.8) * n / k)) % n).astype(int) for i in range(k)]
        courses.append(np.stack([v[a].mean(0) for a in at]))
    cx, rx = settle([_count_fit(c, max_count) for c in courses])

    offset = 0.0                     # shift from one course to the next, in units: 0 stacked, 0.5 running bond, 0.33 third bond
    if cx and cy:
        f = np.fft.rfft(courses[1] - courses[1].mean(1, keepdims=True), axis=1)
        shift = np.fft.irfft((f * np.conj(np.roll(f, 1, 0)))[1:].sum(0), n=n)
        unit = np.interp((np.arange(cx)[:, None] + np.arange(64) / 64) * n / cx, np.arange(n), shift, period=n).mean(0)
        offset = round(float(np.argmax(unit)) / 64, 2)
        offset = min(offset, round(1 - offset, 2))
    return {
        "count_x": cx, "strength_x": rx,
        "count_y": cy, "strength_y": ry,
        "running_bond": bool(cx and cy and offset > 0.4), "row_offset": offset,
    }


def seam_score(rgb: np.ndarray) -> dict:
    """Measure border-to-border jump vs interior step (< 1.6 means seamlessly tileable)
    and classify likely layout: tiling, horizontal_trim, vertical_trim, or uv_atlas."""
    g = luminance(rgb).astype(np.float64)
    if g.shape[0] < 2 or g.shape[1] < 2:
        return {"x_ratio": 1.0, "y_ratio": 1.0, "tileable": True, "layout": "tiling"}
    dx_int = float(np.abs(g[:, 1:] - g[:, :-1]).mean()) + 1e-8
    dy_int = float(np.abs(g[1:, :] - g[:-1, :]).mean()) + 1e-8
    dx_edge = float(np.abs(g[:, 0] - g[:, -1]).mean())
    dy_edge = float(np.abs(g[0, :] - g[-1, :]).mean())
    rx = dx_edge / dx_int
    ry = dy_edge / dy_int
    tx = rx < 1.6
    ty = ry < 1.6
    if tx and ty:
        layout = "tiling"
    elif tx and ry > 2.2:
        layout = "horizontal_trim"
    elif ty and rx > 2.2:
        layout = "vertical_trim"
    elif rx > 2.2 or ry > 2.2:
        layout = "uv_atlas"
    else:
        layout = "near_tiling"
    return {"x_ratio": round(rx, 2), "y_ratio": round(ry, 2), "tileable": bool(tx and ty), "layout": layout}


# --------------------------------------------------------------------------- auto-crop picker


def pick_detail_crops(rgb: np.ndarray, crop_px: int = 192, count: int = 3) -> list[tuple[int, int, int]]:
    """Pick ``count`` non-overlapping high-detail (x, y, size) crops by Sobel edge energy + variance."""
    h, w = rgb.shape[:2]
    sz = min(crop_px, h, w)
    if sz < 32:
        return [(0, 0, sz)] * count
    gray = luminance(rgb)
    score_map = sobel_mag(gray) * 0.7 + np.abs(gray - gray.mean()) * 0.3

    # Integral image for fast sliding-window sums
    ii = np.pad(score_map.astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    step = max(sz // 4, 8)
    cands = []
    for y in range(0, h - sz + 1, step):
        for x in range(0, w - sz + 1, step):
            s = ii[y + sz, x + sz] - ii[y, x + sz] - ii[y + sz, x] + ii[y, x]
            cands.append((float(s), x, y))
    cands.sort(reverse=True)

    chosen: list[tuple[int, int, int]] = []
    for _s, x, y in cands:
        if all(abs(x - cx) >= sz or abs(y - cy) >= sz for cx, cy, _ in chosen):
            chosen.append((x, y, sz))
            if len(chosen) >= count:
                break
    if len(chosen) < count:
        min_dist = sz * 0.75
        for _s, x, y in cands:
            if all(math.hypot(x - cx, y - cy) >= min_dist for cx, cy, _ in chosen):
                chosen.append((x, y, sz))
                if len(chosen) >= count:
                    break
    while len(chosen) < count:
        chosen.append((0, 0, sz))
    return chosen


# --------------------------------------------------------------------------- nearest local base scan matcher


def match_local_scans(lum_bands: list[dict], lum_mean: float, sat_mean: float,
                      scan_root: Path | None, top_k: int = 3) -> list[dict]:
    """Rank local scan folders under ``scan_root`` by colour + FFT band similarity."""
    if scan_root is None or not scan_root.is_dir():
        return []
    target_amps = np.array([b["amp"] for b in lum_bands], dtype=np.float64)
    target_v = np.array([b["V"] for b in lum_bands], dtype=np.float64)
    target_h = np.array([b["H"] for b in lum_bands], dtype=np.float64)
    results = []
    for d in sorted(scan_root.iterdir()):
        alb = d / "albedo.png"
        if not d.is_dir() or not alb.is_file():
            continue
        try:
            im = np.asarray(Image.open(alb).convert("RGB").resize((256, 256), Image.Resampling.BOX),
                            dtype=np.float32) / 255.0
        except OSError:
            continue
        l_arr = luminance(im)
        s_arr = saturation(im)
        b_list = fft_bands(l_arr)
        amps = np.array([b["amp"] for b in b_list], dtype=np.float64)
        vs = np.array([b["V"] for b in b_list], dtype=np.float64)
        hs = np.array([b["H"] for b in b_list], dtype=np.float64)
        # Spectrum distance (scale-normalized shape + magnitude) + colour distance
        spec_d = float(np.abs(amps - target_amps).mean() * 12.0 + np.abs(vs - target_v).mean() * 0.5
                       + np.abs(hs - target_h).mean() * 0.5)
        col_d = abs(float(l_arr.mean()) - lum_mean) * 1.5 + abs(float(s_arr.mean()) - sat_mean) * 0.8
        dist = spec_d + col_d
        results.append({"name": d.name, "distance": round(dist, 4)})
    results.sort(key=lambda r: r["distance"])
    return results[:top_k]


# --------------------------------------------------------------------------- main analysis + sheet


def analyze_image(path: str | Path, *, scan_root: Path | None = None, k_colors: int = 6) -> tuple[dict, dict]:
    """Analyze a single reference image -> (report_dict, viz_arrays_dict)."""
    p = Path(path)
    rgb = load_rgb(p)
    h, w = rgb.shape[:2]
    lum = luminance(rgb)
    sat = saturation(rgb)
    palette, quant = extract_palette(rgb, k=k_colors)
    bands = fft_bands(lum)
    grid = detect_grid_period(lum)
    structure, struct_vis = extract_structure(lum, grid)
    seam = seam_score(rgb)
    crop_sz = min(max(min(h, w) // 4, 128), 256, h, w)
    crops = pick_detail_crops(rgb, crop_px=crop_sz, count=3)
    nearest = match_local_scans(bands, float(lum.mean()), float(sat.mean()), scan_root)

    report = {
        "file": str(p),
        "size": [w, h],
        "seam": seam,
        "lum": {f"p{q}": round(float(v), 4) for q, v in zip(PCTS, np.percentile(lum, PCTS))}
               | {"mean": round(float(lum.mean()), 4), "std": round(float(lum.std()), 4)},
        "sat": {f"p{q}": round(float(v), 4) for q, v in zip(PCTS, np.percentile(sat, PCTS))}
               | {"mean": round(float(sat.mean()), 4), "std": round(float(sat.std()), 4)},
        "edge_mean": round(float(sobel_mag(lum).mean()), 5),
        "structure": structure,
        "palette": palette,
        "material_colors": material_colors(rgb),
        "grid": grid,
        "bands": bands,
        "crops": [{"x": x, "y": y, "size": s} for x, y, s in crops],
        "nearest_scans": nearest,
    }
    viz = {"rgb": rgb, "quant": quant, "struct": struct_vis, "crops": crops}
    return report, viz


def build_deconstruct_sheet(report: dict, viz: dict, panel_px: int = 384) -> Image.Image:
    """Build a 4x2 visual breakdown sheet:
      Row 1: Full image | 2x2 tiled check | Sobel edge/structure map | Quantized palette clusters
      Row 2: Auto detail crop 1 (2x zoom) | Crop 2 (2x zoom) | Crop 3 (2x zoom) | Palette swatches & blueprint
    """
    gap = 8
    lab = 20
    cols, rows = 4, 2
    W = cols * panel_px + (cols + 1) * gap
    H = rows * (panel_px + lab) + (rows + 1) * gap
    sheet = Image.new("RGB", (W, H), (22, 22, 25))
    d = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=13)

    def to_pil(a: np.ndarray) -> Image.Image:
        u8 = np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8)
        return Image.fromarray(u8, "RGB" if a.ndim == 3 else "L").convert("RGB")

    def put(col: int, row: int, title: str, im: Image.Image):
        x = gap + col * (panel_px + gap)
        y = gap + row * (panel_px + lab + gap)
        d.text((x + 2, y + 3), title, fill=(225, 225, 225), font=font)
        if im.size != (panel_px, panel_px):
            im = im.resize((panel_px, panel_px), Image.Resampling.LANCZOS)
        sheet.paste(im, (x, y + lab))

    rgb = viz["rgb"]
    full_im = to_pil(rgb)
    # Mark crop boxes on the full image so the LLM knows where each zoom came from
    marked = full_im.resize((panel_px, panel_px), Image.Resampling.LANCZOS)
    md = ImageDraw.Draw(marked)
    sx = panel_px / rgb.shape[1]
    sy = panel_px / rgb.shape[0]
    for idx, (cx, cy, csz) in enumerate(viz["crops"]):
        x0, y0 = int(cx * sx), int(cy * sy)
        x1, y1 = int((cx + csz) * sx), int((cy + csz) * sy)
        md.rectangle([x0, y0, x1, y1], outline=(255, 210, 60), width=2)
        md.text((x0 + 4, y0 + 2), str(idx + 1), fill=(255, 210, 60), font=font)
    put(0, 0, f"Reference ({report['size'][0]}x{report['size'][1]}) + crop boxes", marked)

    # 2x2 tiled preview
    half = panel_px // 2
    tile_sq = full_im.resize((half, half), Image.Resampling.LANCZOS)
    tiled = Image.new("RGB", (panel_px, panel_px))
    for ty in (0, half):
        for tx in (0, half):
            tiled.paste(tile_sq, (tx, ty))
    seam_txt = "tileable" if report["seam"]["tileable"] else f"seam x={report['seam']['x_ratio']} y={report['seam']['y_ratio']}"
    put(1, 0, f"Tiled 2x2 ({seam_txt})", tiled)

    # Oriented line & shape map + detected repeating unit wireframe overlay (top-left 3x3 cells)
    struct_im = to_pil(viz["struct"]).resize((panel_px, panel_px), Image.Resampling.LANCZOS)
    g = report["grid"]
    if g.get("count_x") and g.get("count_y"):
        sd = ImageDraw.Draw(struct_im)
        cw = panel_px / g["count_x"]
        ch = panel_px / g["count_y"]
        rb = bool(g.get("running_bond"))
        max_r = min(4, g["count_y"])
        max_c = min(3, g["count_x"])
        for row_i in range(max_r):
            y0 = int(round(row_i * ch))
            y1 = int(round((row_i + 1) * ch))
            x_off = (0.5 * cw) if (rb and row_i % 2 == 1) else 0.0
            for col_i in range(max_c):
                x0 = int(round(col_i * cw + x_off))
                x1 = int(round((col_i + 1) * cw + x_off))
                if x1 <= panel_px:
                    sd.rectangle([x0, y0, x1, y1], outline=(110, 255, 130), width=1)
    put(2, 0, "Lines (C=H, M=V, Y=diag/curve) + unit guide", struct_im)
    put(3, 0, f"Palette clusters (k={len(report['palette'])})", to_pil(viz["quant"]))

    # Row 2: 3 auto-selected zoomed detail crops (nearest/Lanczos zoom so micro-detail is unmistakable)
    for idx, (cx, cy, csz) in enumerate(viz["crops"][:3]):
        sub = rgb[cy:cy + csz, cx:cx + csz]
        zoom = to_pil(sub).resize((panel_px, panel_px), Image.Resampling.NEAREST
                                  if csz <= panel_px // 2 else Image.Resampling.LANCZOS)
        put(idx, 1, f"Detail crop #{idx + 1} ({csz}px at {cx},{cy}, zoomed)", zoom)

    # Panel (3, 1): Palette swatches + key blueprint text
    info = Image.new("RGB", (panel_px, panel_px), (28, 28, 32))
    idraw = ImageDraw.Draw(info)
    y_cur = 10
    idraw.text((10, y_cur), "Dominant Palette (sRGB hex, area %):", fill=(220, 220, 220), font=font)
    y_cur += 22
    for entry in report["palette"]:
        c = tuple(int(round(v * 255)) for v in entry["rgb"])
        idraw.rectangle([10, y_cur, 44, y_cur + 22], fill=c, outline=(120, 120, 120))
        idraw.text((52, y_cur + 4), f"{entry['hex']}   {entry['share_pct']:5.1f}%   lum {entry['lum']:.2f}  sat {entry['sat']:.2f}",
                   fill=(230, 230, 230), font=font)
        y_cur += 28
    y_cur += 8
    g = report["grid"]
    gx = str(g["count_x"]) if g["count_x"] else "none"
    gy = str(g["count_y"]) if g["count_y"] else "none"
    bond = " (running bond)" if g.get("running_bond") else ""
    idraw.text((10, y_cur), f"Detected grid: ({gx}, {gy}){bond}", fill=(240, 210, 110), font=font)
    y_cur += 20
    st = report["structure"]
    if st.get("unit_shape"):
        idraw.text((10, y_cur), f"Unit shape: {st['unit_shape']}", fill=(140, 240, 160), font=font)
        y_cur += 20
    idraw.text((10, y_cur), f"Lines: {st['line_style']}", fill=(195, 220, 240), font=font)
    y_cur += 19
    idraw.text((10, y_cur), f"Axis: {st['orientation']} (axis {st['axis_aligned_share']:.0%})", fill=(185, 210, 230), font=font)
    y_cur += 20
    idraw.text((10, y_cur), f"Lum p5/p50/p95: {report['lum']['p5']:.2f} / {report['lum']['p50']:.2f} / {report['lum']['p95']:.2f}",
               fill=(210, 210, 210), font=font)
    y_cur += 20
    idraw.text((10, y_cur), f"Sat p5/p50/p95: {report['sat']['p5']:.2f} / {report['sat']['p50']:.2f} / {report['sat']['p95']:.2f}",
               fill=(210, 210, 210), font=font)
    y_cur += 24
    if report["nearest_scans"]:
        idraw.text((10, y_cur), "Nearest local base scans:", fill=(180, 210, 240), font=font)
        y_cur += 18
        for s in report["nearest_scans"][:3]:
            idraw.text((14, y_cur), f"- {s['name']} (d={s['distance']:.3f})", fill=(200, 200, 200), font=font)
            y_cur += 17
    put(3, 1, "Palette & Blueprint", info)
    return sheet


def format_report(report: dict) -> str:
    """Plain-text blueprint printed by ``patina analyze``."""
    layout = report["seam"].get("layout", "tiling")
    lines = [
        f"== Reference Blueprint: {Path(report['file']).name} ({report['size'][0]}x{report['size'][1]})",
        f"Tiling seam ratio: x={report['seam']['x_ratio']} y={report['seam']['y_ratio']} "
        f"({'tileable' if report['seam']['tileable'] else 'NOT seamlessly tileable'}, layout={layout})",
    ]
    if layout == "uv_atlas":
        lines.append(
            "UV-MAPPING WARNING: likely UV-mapped atlas for an existing mesh. Stay strictly within "
            "all predefined UV island edges, panel borders, straps, and cutouts at their exact (x, y) "
            "coordinates (do NOT shift, jitter, warp across borders, or force-tile)."
        )
    elif layout == "horizontal_trim":
        lines.append(
            "UV-MAPPING WARNING: likely horizontal trim sheet (tiles along X, fixed bands along Y). "
            "Keep all horizontal band Y-coordinates locked to the reference so mesh UVs align."
        )
    elif layout == "vertical_trim":
        lines.append(
            "UV-MAPPING WARNING: likely vertical trim sheet (tiles along Y, fixed bands along X). "
            "Keep all vertical band X-coordinates locked to the reference so mesh UVs align."
        )
    lines += [
        f"Luminance: p5={report['lum']['p5']:.3f}  p50={report['lum']['p50']:.3f}  "
        f"p95={report['lum']['p95']:.3f}  std={report['lum']['std']:.3f}",
        f"Saturation: p5={report['sat']['p5']:.3f}  p50={report['sat']['p50']:.3f}  "
        f"p95={report['sat']['p95']:.3f}  std={report['sat']['std']:.3f}",
        f"Edge density (mean Sobel): {report['edge_mean']:.4f}",
        "Dominant Palette (sRGB hex, area share):",
    ]
    for e in report["palette"]:
        sp = e.get("spatial", "")
        tag = f"  [{sp}, {e.get('near_seam_pct', 0):.0f}% near seams]" if sp and sp != "broad" else ""
        lines.append(f"  {e['hex']}  {e['share_pct']:5.1f}%  (lum {e['lum']:.2f}, sat {e['sat']:.2f}){tag}")
    lines.append(f"Colours it is mixed from, grouped by hue: palette(colors={palette_stops(report['material_colors'])})")
    g = report["grid"]
    st = report["structure"]
    bond = (" [half-bond running bond, row_offset=0.5]" if g.get("running_bond") else
            f" [each course shifted by {g['row_offset']:.2f} of a unit]" if g.get("row_offset", 0) > 0.1 else "")
    shape_txt = f" | unit shape: {st['unit_shape']}" if st.get("unit_shape") else ""
    lines.append(
        "Repeating units: " + (f"count_x={g['count_x']} (certainty {g['strength_x']:.2f}), " if g["count_x"] else "no clear count across, ")
        + (f"count_y={g['count_y']} (certainty {g['strength_y']:.2f})" if g["count_y"] else "no clear count down") + f"{bond}{shape_txt}"
        + ("" if g["count_x"] and g["count_y"] else "; if you see bricks, tiles or planks, count them by eye")
    )
    lines.append(
        f"Structure & lines: {st['line_style']}, {st['orientation']} "
        f"(macro_edge={st['macro_edge']:.4f}, micro_grain={st['micro_grain']:.4f}, axis_share={st['axis_aligned_share']:.2f})"
    )
    lines.append("Frequency bands (cycles/tile: amplitude, V / H / D direction shares):")
    for b in report["bands"]:
        lo, hi = b["band"]
        tag = ""
        if b["V"] > b["H"] + 0.15:
            tag = "  [vertical streaks]"
        elif b["H"] > b["V"] + 0.15:
            tag = "  [horizontal streaks]"
        lines.append(f"  {lo:>3}-{hi:<4}  amp {b['amp']:.4f}  var {b['share_of_var']*100:4.1f}%  "
                     f"V {b['V']:.2f}  H {b['H']:.2f}  D {b['D']:.2f}{tag}")
    if report["nearest_scans"]:
        lines.append("Nearest local base scans (candidates for scan(...)):")
        for s in report["nearest_scans"]:
            lines.append(f"  - {s['name']}  (distance {s['distance']:.4f})")
    return "\n".join(lines)
