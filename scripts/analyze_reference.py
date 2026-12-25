"""General measures of a PBR set (albedo, roughness, height, normal), and their comparison.

Usage:
  .venv/bin/python scripts/analyze_reference.py REF_DIR            # measures of one set
  .venv/bin/python scripts/analyze_reference.py REF_DIR --json

REF_DIR holds albedo.png, roughness.png, normal.png and height.png (or displacement.png), as
written by scripts/import_megascans.py. `scripts/compare_reference.py` imports this module and
prints the same measures for a recipe next to the reference, with flags.

Nothing here is tied to one material (): no fixed roughness bins, no
"grey" share, no absolute step threshold, no physical displacement depth (only
scale-free height measures are used: recipes and scans need not be equally deep). Both sides are
box-resized to 1024 before measuring.

Definitions:
- luminance = mean of the sRGB channels; saturation = (max - min) / max (0 where max is 0).
- W1(a, b) = mean absolute difference of the two sorted sample arrays (Wasserstein-1).
- bands: annuli of the FFT in cycles per tile [1,4) [4,16) [16,64) [64,256) [256,512).
  amplitude = sqrt of the band's energy (= the std the band contributes). Direction shares: the
  fraction of the band's energy within 20 degrees of the x axis (variation along x = vertical
  stripes, "V"), within 20 degrees of the y axis (horizontal stripes, "H"), and within 10 degrees
  of the diagonals ("D").
- peaks: 64-bin roughness histogram over 0..1 (edge bins included), smoothed with 1-4-6-4-1; a
  local maximum counts when the lowest point between it and its nearest taller peak is below 70 %
  of its height, and it holds at least 3 % of the tallest bin (smaller bumps are sampling noise).
- edge character: share of texels whose roughness step to the next texel (right or down, wrapped)
  exceeds a third of that map's own std.
- relief: std of the normal map's x and y (0..1 PNG units), total and split at 64 cycles per tile.
- normals against height: correlation of the normal map's slopes with those of the height, across and down (1 = the same relief, below 0 =
  the normals are upside down, 0 = nothing to do with each other), and the depth: the range of height 0..1, in tile widths, that gives
  the slopes of the normals (patina/preview/surface.py, ``agreement``).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from patina.preview import surface  # noqa: E402

SIZE = 1024
BANDS = ((1, 4), (4, 16), (16, 64), (64, 256), (256, 512))
PCTS = (1, 5, 25, 50, 75, 95, 99)
CORRS = (("rough", "lum"), ("rough", "sat"), ("height", "rough"), ("height", "lum"), ("height", "sat"))
PEAK_VALLEY = 0.7
PEAK_FLOOR = 0.03


# --------------------------------------------------------------------------- loading


def box(a: np.ndarray, size: int = SIZE) -> np.ndarray:
    """Box-resize a float array (h, w[, c]) to size x size (integer factors exact, else PIL BOX)."""
    h = a.shape[0]
    if h == size:
        return a.astype(np.float32)
    if h % size == 0:
        f = h // size
        sh = (size, f, size, f) + a.shape[2:]
        return a.reshape(sh).mean(axis=(1, 3)).astype(np.float32)
    chans = [a] if a.ndim == 2 else [a[..., i] for i in range(a.shape[2])]
    out = [np.asarray(Image.fromarray(c.astype(np.float32), "F").resize((size, size), Image.Resampling.BOX))
           for c in chans]
    return (out[0] if a.ndim == 2 else np.stack(out, -1)).astype(np.float32)


def load_png(path: pathlib.Path, mode: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert(mode), dtype=np.float32) / 255.0


def load_set(d: pathlib.Path) -> dict:
    """A reference folder -> maps at native size: albedo (sRGB 0..1, h x w x 3), rough, height,
    normal (0..1 PNG units, h x w x 3; turned y down as a recipe's when the height says it is y up)."""
    hp = d / "height.png"                 # 16 bit in an imported scan
    if not hp.is_file():
        hp = d / "displacement.png"
    with Image.open(hp) as im:
        h = np.asarray(im, np.float32) / 65535 if im.mode.startswith("I") else np.asarray(im.convert("L"), np.float32) / 255
    m = {"albedo": load_png(d / "albedo.png", "RGB"), "rough": load_png(d / "roughness.png", "L"),
         "height": h, "normal": load_png(d / "normal.png", "RGB")}
    down = fit(box(m["height"]), box(m["normal"]))["down"]
    if down is not None and down < 0:
        m["normal"][..., 1] = 1 - m["normal"][..., 1]
    return m


def fit(height: np.ndarray, normal01: np.ndarray) -> dict:
    """The normals against the slopes of the height: {"across", "down", "depth"}, all None where one of them is flat."""
    n = normal01 * 2 - 1
    n = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
    if np.ptp(height) < 1e-5 or np.abs(n[..., :2]).max() < 0.01:
        return {"across": None, "down": None, "depth": None}
    return surface.agreement(height, n)


# --------------------------------------------------------------------------- measures


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    if a.std() < 1e-6 or b.std() < 1e-6:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def saturation(albedo: np.ndarray) -> np.ndarray:
    mx = albedo.max(2)
    mn = albedo.min(2)
    return np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0).astype(np.float32)


def bands(x: np.ndarray) -> list[dict]:
    n = x.shape[0]
    F = np.fft.fft2(x.astype(np.float64) - x.mean())
    P = np.abs(F) ** 2 / x.size ** 2
    fy = np.fft.fftfreq(n, 1.0 / n)[:, None]
    fx = np.fft.fftfreq(n, 1.0 / n)[None, :]
    r = np.hypot(fx, fy)
    ang = np.degrees(np.arctan2(np.abs(fy), np.abs(fx)))
    total = P.sum()
    out = []
    for lo, hi in BANDS:
        m = (r >= lo) & (r < hi)
        e = P[m].sum()

        def sh(mm, e=e):
            return float(P[mm].sum() / e) if e > 0 else float("nan")

        out.append({"band": [lo, hi], "amp": float(math.sqrt(e)),
                    "share_of_var": float(e / total) if total > 0 else 0.0,
                    "V": sh(m & (ang < 20)), "H": sh(m & (ang > 70)),
                    "D": sh(m & (ang > 35) & (ang < 55))})
    return out


def split_std(x: np.ndarray, cut: float = 64.0) -> tuple[float, float, float]:
    """(total, below cut, at and above cut) std of x, split in the FFT at `cut` cycles per tile."""
    n = x.shape[0]
    F = np.fft.fft2(x.astype(np.float64))
    fy = np.fft.fftfreq(n, 1.0 / n)[:, None]
    fx = np.fft.fftfreq(n, 1.0 / n)[None, :]
    hi = np.hypot(fx, fy) >= cut
    xh = np.fft.ifft2(np.where(hi, F, 0)).real
    xl = x - xh
    return float(x.std()), float(xl.std()), float(xh.std())


def peaks(r: np.ndarray) -> list[float]:
    """Roughness peak positions (bin centres), ."""
    h = np.histogram(r, 64, (0.0, 1.0))[0].astype(np.float64) / r.size
    k = np.array([1, 4, 6, 4, 1], dtype=np.float64) / 16.0
    s = np.convolve(np.pad(h, 2, mode="reflect"), k, mode="valid")
    top = s.max()
    cand = []
    for i in range(64):
        left = s[i - 1] if i > 0 else -1.0
        right = s[i + 1] if i < 63 else -1.0
        if s[i] > left and s[i] >= right and s[i] >= PEAK_FLOOR * top:
            cand.append(i)
    keep = []
    for i in cand:
        taller = [j for j in cand if s[j] > s[i]]
        if not taller:
            keep.append(i)
            continue
        j = min(taller, key=lambda j: abs(j - i))
        lo, hi = sorted((i, j))
        if s[lo:hi + 1].min() < PEAK_VALLEY * s[i]:
            keep.append(i)
    return [round((i + 0.5) / 64, 3) for i in keep]


def pct(x: np.ndarray) -> dict:
    return {f"p{q}": float(v) for q, v in zip(PCTS, np.percentile(x, PCTS))}


def edge_share(r: np.ndarray) -> float:
    s = r.std()
    if s <= 0:
        return 0.0
    dx = np.abs(np.roll(r, -1, 1) - r)
    dy = np.abs(np.roll(r, -1, 0) - r)
    return float((np.maximum(dx, dy) > s / 3.0).mean())


def fifths(r: np.ndarray, albedo: np.ndarray, sat: np.ndarray, height: np.ndarray) -> list[dict]:
    """Texels ordered by roughness, split in five equal groups: roughness range, mean albedo (hex),
    mean saturation, mean height rank (0 = lowest texel of the map, 1 = highest)."""
    order = np.argsort(r.ravel(), kind="stable")
    hr = np.empty(height.size, dtype=np.float64)
    hr[np.argsort(height.ravel(), kind="stable")] = np.arange(height.size) / max(height.size - 1, 1)
    a = albedo.reshape(-1, 3)
    rr = r.ravel()
    ss = sat.ravel()
    out = []
    for k, idx in enumerate(np.array_split(order, 5)):
        c = np.clip(a[idx].mean(0) * 255 + 0.5, 0, 255).astype(int)
        out.append({"fifth": k + 1, "rough": [float(rr[idx].min()), float(rr[idx].max())],
                    "albedo": f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}",
                    "sat": float(ss[idx].mean()), "height_rank": float(hr[idx].mean())})
    return out


def measure(maps: dict) -> dict:
    """Maps at any size (albedo sRGB 0..1, rough, height, normal 0..1) -> the measures, at 1024."""
    a = box(maps["albedo"])
    r = box(maps["rough"])
    h = box(maps["height"])
    n = box(maps["normal"])
    lum = a.mean(2)
    sat = saturation(a)
    lo, hi = np.percentile(r, (0.5, 99.5))
    fields = {"rough": r, "lum": lum, "sat": sat, "height": h}
    hs = float(h.std())
    hb = bands(h)
    for b in hb:
        b["amp_rel"] = b["amp"] / hs if hs > 0 else float("nan")
    return {
        "rough": {**pct(r), "mean": float(r.mean()), "std": float(r.std()), "peaks": peaks(r),
                  "hist_range": [float(lo), float(hi)]},
        "lum": {**pct(lum), "std": float(lum.std())},
        "sat": {**pct(sat), "std": float(sat.std())},
        "corr": {f"{x}~{y}": _corr(fields[x], fields[y]) for x, y in CORRS},
        "fifths": fifths(r, a, sat, h),
        "bands": {"rough": bands(r), "lum": bands(lum), "height": hb},
        "edge": edge_share(r),
        "relief": {"nx": split_std(n[..., 0]), "ny": split_std(n[..., 1])},
        "height_std": hs,
        "fit": {**fit(h, n), "flat": float(np.ptp(h)) < 1e-5, "stated": maps.get("depth")},
        "_arrays": {"rough": r, "lum": lum, "sat": sat},
    }


def w1(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(a.ravel())
    b = np.sort(b.ravel())
    if a.size != b.size:
        q = np.linspace(0, 1, min(a.size, b.size))
        a, b = np.quantile(a, q), np.quantile(b, q)
    return float(np.abs(a - b).mean())


def hist32(r: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if hi - lo < 1e-6:
        lo, hi = lo - 0.01, hi + 0.01
    return np.histogram(np.clip(r, lo, hi), 32, (lo, hi))[0].astype(np.float64) / r.size


# --------------------------------------------------------------------------- report

# Starting values (): they need a pass over a few recipe / reference
# pairs before a clean report counts as a pass. band_min_var: direction shares of a band that
# holds under 2 % of the reference map's variance are noise and are not flagged.
FLAG = {"p50": 0.03, "std_ratio": (0.7, 1.4), "w1": 0.03, "corr": 0.3, "corr_sign": 0.3,
        "amp_ratio": (0.5, 2.0), "share": 0.15, "edge": 0.15, "relief": (0.8, 1.25),
        "band_min_var": 0.02, "agree": 0.5, "depth": (0.5, 2.0)}


def _f(v, w=6, d=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return f"{'n/a':>{w}}"
    return f"{v:{w}.{d}f}"


def _ratio_bad(a, b, lim):
    if b <= 0:
        return a > 0
    q = a / b
    return not (lim[0] <= q <= lim[1])


def report(ref: dict, rec: dict | None = None, names=("reference", "recipe")) -> tuple[str, list[str]]:
    """Text report of one set, or of a recipe against a reference with flags. Returns (text, flags)."""
    sides = [ref] + ([rec] if rec is not None else [])
    L: list[str] = []
    flags: list[str] = []

    def flag(cond, msg):
        if cond:
            flags.append(msg)
            return "  <-"
        return ""

    head = "".join(f"{n[:10]:>11}" for n in names[: len(sides)])
    L.append("ROUGHNESS VALUES" + " " * 10 + head)
    for k in [f"p{q}" for q in PCTS] + ["mean", "std"]:
        row = f"  {k:24}" + "".join(f"{_f(s['rough'][k], 11)}" for s in sides)
        if rec is not None and k == "p50":
            row += flag(abs(rec["rough"]["p50"] - ref["rough"]["p50"]) > FLAG["p50"], "roughness p50")
        if rec is not None and k == "std":
            row += flag(_ratio_bad(rec["rough"]["std"], ref["rough"]["std"], FLAG["std_ratio"]),
                        "roughness std")
        L.append(row)
    for s, n in zip(sides, names):
        L.append(f"  peaks, {n[:16]:16} {len(s['rough']['peaks'])} at "
                 + ", ".join(f"{p:.2f}" for p in s["rough"]["peaks"]))
    if rec is not None:
        if len(rec["rough"]["peaks"]) != len(ref["rough"]["peaks"]):
            flags.append("roughness peak count")
            L[-1] += "  <-"
        d = w1(ref["_arrays"]["rough"], rec["_arrays"]["rough"])
        L.append(f"  W1 roughness              {d:9.4f}" + flag(d > FLAG["w1"], "roughness W1"))
    lo, hi = ref["rough"]["hist_range"]
    L.append(f"  histogram, 32 bins over the reference's p0.5..p99.5 = {lo:.3f}..{hi:.3f} (% per bin)")
    for s, n in zip(sides, names):
        h = hist32(s["_arrays"]["rough"], lo, hi)
        L.append(f"    {n[:10]:10} " + " ".join(f"{v * 100:2.0f}" for v in h))

    L.append("ROUGHNESS TO COLOUR (texels ordered by roughness, in fifths)")
    for s, n in zip(sides, names):
        L.append(f"  {n}:")
        for f in s["fifths"]:
            L.append(f"    {f['fifth']}: rough {f['rough'][0]:.2f}-{f['rough'][1]:.2f}  albedo {f['albedo']}"
                     f"  sat {f['sat']:.2f}  height rank {f['height_rank']:.2f}")

    L.append("ALBEDO VALUES" + " " * 13 + head)
    for m in ("lum", "sat"):
        for k in [f"p{q}" for q in PCTS] + ["std"]:
            L.append(f"  {m} {k:20}" + "".join(f"{_f(s[m][k], 11)}" for s in sides))
        if rec is not None:
            d = w1(ref["_arrays"][m], rec["_arrays"][m])
            L.append(f"  W1 {m:22}{d:9.4f}" + flag(d > FLAG["w1"], f"{m} W1"))

    L.append("CORRELATIONS" + " " * 14 + head)
    for k in ref["corr"]:
        a = ref["corr"][k]
        row = f"  {k:24}" + "".join(f"{_f(s['corr'][k], 11, 2)}" for s in sides)
        if rec is not None:
            b = rec["corr"][k]
            bad = (math.isnan(b) and not math.isnan(a)) or (
                not math.isnan(a) and not math.isnan(b)
                and ((abs(a) > FLAG["corr_sign"] and np.sign(a) != np.sign(b)) or abs(a - b) > FLAG["corr"]))
            row += flag(bad, f"correlation {k}")
        L.append(row)

    L.append("LAYOUT (per band in cycles per tile: amplitude, then V / H / D direction shares; "
             + " | ".join(names[: len(sides)]) + ")")
    for m in ("rough", "lum", "height"):
        L.append(f"  {m}" + ("  (amplitude / the height's own std)" if m == "height" else ""))
        for i, (blo, bhi) in enumerate(BANDS):
            key = "amp_rel" if m == "height" else "amp"
            row = f"    {blo:>3}-{bhi:<4}"
            for s in sides:
                b = s["bands"][m][i]
                row += f"  {_f(b[key], 7, 4)}  {_f(b['V'], 4, 2)} {_f(b['H'], 4, 2)} {_f(b['D'], 4, 2)}"
            if rec is not None:
                a, b = ref["bands"][m][i], rec["bands"][m][i]
                bad = []
                if m != "height" and _ratio_bad(b["amp"], a["amp"], FLAG["amp_ratio"]):
                    bad.append("amplitude")
                if a["share_of_var"] >= FLAG["band_min_var"]:
                    for d in ("V", "H", "D"):
                        if abs(a[d] - b[d]) > FLAG["share"]:
                            bad.append(d)
                row += flag(bool(bad), f"{m} band {blo}-{bhi}: {', '.join(bad)}")
            L.append(row)

    L.append("EDGE CHARACTER (share of texels whose roughness step exceeds 1/3 of the map's std)")
    row = "  " + " " * 24 + "".join(f"{_f(s['edge'], 11)}" for s in sides)
    if rec is not None:
        row += flag(abs(rec["edge"] - ref["edge"]) > FLAG["edge"], "edge character")
    L.append(row)

    L.append("RELIEF (normal map std in 0..1 PNG units: total / below 64 cycles / 64 and up)")
    for ax in ("nx", "ny"):
        row = f"  {ax:8}" + "".join(f"   {s['relief'][ax][0]:.4f} {s['relief'][ax][1]:.4f} {s['relief'][ax][2]:.4f}"
                                     for s in sides)
        if rec is not None:
            a, b = ref["relief"][ax], rec["relief"][ax]
            bad = _ratio_bad(b[1], a[1], FLAG["relief"]) or _ratio_bad(b[2], a[2], FLAG["relief"])
            row += flag(bad, f"relief {ax}")
        L.append(row)

    L.append("NORMALS AGAINST HEIGHT (1 = the same relief, below 0 = upside down, 0 = unrelated; depth in tile widths)")
    for ax in ("across", "down"):
        row = f"  {ax:24}" + "".join(_f(s["fit"][ax], 11, 2) for s in sides)
        if rec is not None and ref["fit"][ax] is not None and rec["fit"][ax] is not None:
            a, b = ref["fit"][ax], rec["fit"][ax]
            row += flag(b < FLAG["agree"] * a, f"the normal map is {'upside down' if ax == 'down' else 'mirrored left to right'} against the height"
                        if b < -0.3 else f"the normal map does not belong to the height ({ax})")
        L.append(row)
    row = "  depth the normals show  " + "".join(_f(s["fit"]["depth"], 11, 4) for s in sides)
    if rec is not None:
        a, b, own = ref["fit"], rec["fit"], rec["fit"]["stated"]
        if b["flat"] and not a["flat"]:
            row += flag(True, "the height map is flat")
        elif own and b["depth"]:
            row += flag(_ratio_bad(own, b["depth"], FLAG["depth"]), f"the height is {own / b['depth']:.2g} times as deep as the normals show")
        elif a["depth"] and b["depth"]:            # no stated depth: the same relief must need the same range of height
            row += flag(_ratio_bad(a["depth"], b["depth"], FLAG["depth"]), f"the height is {a['depth'] / b['depth']:.2g} times as deep as the normals show")
    L.append(row)
    if rec is not None:
        L.append(f"FLAGS ({len(flags)}): " + ("; ".join(flags) if flags else "none"))
    return "\n".join(L), flags


def summary(m: dict) -> dict:
    """The measures without arrays, for --json and for writing into a recipe header."""
    return {k: v for k, v in m.items() if not k.startswith("_")}


def main() -> int:
    ap = argparse.ArgumentParser(allow_abbrev=False, description=__doc__.split("\n\n")[0])
    ap.add_argument("ref", type=pathlib.Path)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    m = measure(load_set(a.ref))
    if a.json:
        print(json.dumps(summary(m), indent=1))
    else:
        print(f"== {a.ref.name}")
        print(report(m, names=(a.ref.name,))[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
