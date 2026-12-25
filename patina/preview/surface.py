"""What makes a set of maps read as a real surface: numbers for the shape of its detail, its relief and its gloss.

``measure(maps)`` works on one material alone, so it needs no picture with the same layout. ``check(m, limits)`` compares the
numbers with what real scans show and says in plain words what is wrong. The limits (surface_ranges.json) are measured on scans by
scripts/measure_surface_ranges.py, never set by hand:

- crispness:  contrast of the finest detail (2-4 pixels) against the next coarser (4-8). Real surfaces keep about the same contrast from
              size to size (ratio near 1); a blurred or enlarged picture falls to 0.2-0.5, unrelated pixels (static) rise to 2.
- shape:      real detail has form: strong marks beside calm places, and fine detail that sits where the coarser is. Noise has the
              same contrast everywhere. Measured after the values are spread like a bell curve, so the histogram cannot fake it. For the
              relief the height is rebuilt from the normals first.
- agreement:  the normal map against the slopes of the height, across and down: 1 when they show the same relief, below 0 when the
              normals are upside down, 0 when they have nothing to do with each other.
- relief:     the slope that 5 % of the surface exceeds; gloss: the spread of the roughness.
- repeats:    how often the same patch shows inside one tile.
- copies:     how tightly lightness and roughness follow the height at the size of detail where they do so most (1 = the height map painted
              again). Real dirt, stains and wear lie where water, hands and sun put them, not only where it is deep. Scans: 0.5 on average.
- calm faces, broad patches and the other natural ranges: see RANGES.

Sizes in metres cannot be read off the strength of the detail: two scans of one kind differ more in it than one scan does from itself with
its size stated wrong by 2 (measured on the 16 pairs of scans of one kind).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist

import numpy as np

RANGE_FILE = Path(__file__).with_name("surface_ranges.json")
SIZE = 1024                   # the limits were measured at this size
MIN_SCANS = 8                 # a kind with fewer scans has no range of its own (after 4 scans a fifth lies outside them 2 times in 5)
NO_DETAIL = 0.02              # share of the whole contrast: a quarter of the least any scan has at 2-8 pixels (0.085)
KIND_WORDS = (("asphalt", "asphalt"), ("brick", "masonry"), ("masonry", "masonry"), ("bark", "bark"), ("metal_painted", "painted metal"), ("ground_forest", "forest floor"),
              ("rock", "rocky ground"), ("stone", "rocky ground"), ("ground", "rocky ground"), ("sand", "sand"), ("snow", "snow"), ("water", "water"))
NOT_SOLID = ("water",)        # kinds that say nothing about the others

# Faults no real surface has. Each limit lies in the gap between the scans and the same scans with that fault, as far from both (geometric
# mean of the outermost scan and the fault's 10 % nearest to it). A number instead of a fault: the fault gives 0, so that share of the lowest scan.
HARD = {"crisp_colour": ("low", "enlarged"), "crisp_relief": ("low", "enlarged"), "crisp_gloss": ("low", "enlarged"), "static": ("high", "static"),
        "shape_colour": ("low", "noise"), "shape_relief": ("low", "noise"), "agree_across": ("low", 0.5), "agree_down": ("low", 0.5),
        "gloss": ("low", 0.25), "steep": ("low", 0.25)}
# Natural ranges: name -> scale ("log": ratios count, "lin": differences). Lowest and highest scan, widened on both sides by WIDEN of the width.
RANGES = {"calm": "log", "uneven": "log", "faces": "log", "shape_colour": "lin", "lines": "log", "variety": "log", "contrast": "log", "broad": "log",
          "one_size": "lin", "steep": "log", "gloss": "log", "colour_follows_height": "lin", "hue_spread": "log"}
# Lightness and roughness against the height: name -> what it is called. A note above what 9 of 10 scans stay below.
LINKS = {"colour_copies_height": "colour", "gloss_copies_height": "roughness"}
LINK_SIZES = tuple(2 ** k for k in range(2, 9))          # pixels from one mark to the next
# Real scans lie outside such a range now and then, each by a number or two. The narrowest pair with which at least 90 % of the scans of one half
# pass limits taken from the other half (60 random halves: 93 %).
WIDEN, SOFT_FAILS = 0.4, 3
# (low, high) of recipe / reference when both show the same layout. The scans blurred by a pixel fall to 0.3, enlarged by 2 to 0.6.
SAME = {"crisp_colour": (0.7, 1.5), "crisp_relief": (0.7, 1.5), "crisp_gloss": (0.7, 1.5), "steep": (0.8, 1.25), "gloss": (0.6, 1.7)}


def _radius(n: int) -> np.ndarray:
    return np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None]) * n


def link(a: np.ndarray, h: np.ndarray) -> tuple[float, int]:
    """(how tightly a follows h, -1..1, at the size of detail where it does so most; that size in pixels from mark to mark)."""
    n = a.shape[0]
    fa, fh = (np.fft.rfft2(x - x.mean()) for x in (a, h))
    r = np.maximum(_radius(n), 1e-9)
    twice = np.full(r.shape, 2.0)                        # the half of the spectrum that rfft2 leaves out
    twice[:, 0] = twice[:, -1] = 1
    best = (0.0, LINK_SIZES[0])
    whole = [float((twice * np.abs(f) ** 2).sum()) for f in (fa, fh)]
    for size in LINK_SIZES:
        w = twice * np.exp(-(np.log2(r * size / n) / 0.45) ** 2)
        ea, eh = (float((w * np.abs(f) ** 2).sum()) for f in (fa, fh))
        if ea > 1e-4 * whole[0] and eh > 1e-6 * whole[1]:                                                # there is something at that size
            v = float((w * (fa * np.conj(fh)).real).sum()) / np.sqrt(ea * eh)
            if abs(v) > abs(best[0]):
                best = (float(v), size)
    return best


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).mean() * (b * b).mean()))
    return float((a * b).mean()) / d if d > 1e-12 else 0.0


@lru_cache(maxsize=1)
def _bell() -> np.ndarray:
    return np.array([NormalDist().inv_cdf((i + 0.5) / 4096) for i in range(4096)], np.float32)


def bell(a: np.ndarray) -> np.ndarray:
    """a with its values spread like a bell curve, order kept: noise with any histogram becomes plain noise again."""
    rank = np.empty(a.size, np.int64)
    rank[np.argsort(a, axis=None, kind="stable")] = np.arange(a.size)
    return _bell()[rank * 4096 // a.size].reshape(a.shape)


def slopes(normal: np.ndarray, aspect: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Rise per step across and down of a unit normal map (y down). aspect: height / width of the tile, slopes down are then per row."""
    z = np.maximum(normal[..., 2], 0.08)
    return -normal[..., 0] / z, -normal[..., 1] / z * aspect


def _pair(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    k = a.shape[0] // size[0]
    return a if k <= 1 else np.sqrt((a.reshape(size[0], k, size[1], k) ** 2).mean((1, 3)))


def shape(spectra: list[np.ndarray], n: int) -> float:
    """Form of the detail from 8 cycles per tile to the pixel, 0 for noise: how much stronger the strong marks are than the rest (log of
    the fourth moment over noise's 3) plus how well the strength of one size follows the next coarser (correlation)."""
    r = np.maximum(_radius(n), 1e-3)
    lows = [2 ** k for k in range(3, int(np.log2(n)) - 1)]
    peaky, strength = [], []
    for lo in lows:
        window = np.exp(-0.5 * (np.log2(r / (lo * 1.414)) / 0.45) ** 2).astype(np.float32)
        cell = max(n // lo // 2, 4)
        total, marks = 0.0, []
        for f in spectra:
            b = np.fft.irfft2(f * window, s=(n, n)) ** 2
            marks.append(float((b * b).mean()) / max(float(b.mean()) ** 2, 1e-30))
            total = total + b
        peaky.append(float(np.mean(marks)))
        strength.append(np.sqrt(total.reshape(n // cell, cell, n // cell, cell).mean((1, 3))))
    links = []
    for a, b in zip(strength[1:], strength[2:]):
        b = _pair(b, a.shape)
        links.append(_corr(np.log(a + 0.05 * a.mean() + 1e-9), np.log(b + 0.05 * b.mean() + 1e-9)))
    return float(np.log(np.mean(peaky[1:-1]) / 3) + np.mean(links))


def _octave(power: np.ndarray, r: np.ndarray, lo: float, hi: float) -> float:
    return float(np.sqrt(power[(r >= lo) & (r < hi)].sum()))


def crispness(spectra: list[np.ndarray], n: int) -> float | None:
    """Contrast of the detail 2-4 pixels wide over that 4-8 pixels wide. 0: there is practically none at either size; None: no detail at all."""
    r = _radius(n)
    p = sum(np.abs(f) ** 2 for f in spectra) / float(n) ** 4
    fine, next_, whole = _octave(p, r, n / 4, n / 2), _octave(p, r, n / 8, n / 4), _octave(p, r, 1, n)
    if whole < 1e-6:
        return None
    return fine / next_ if max(fine, next_) > NO_DETAIL * whole else 0.0


def rebuilt_height(normal: np.ndarray) -> np.ndarray:
    """The height whose slopes fit a normal map best (in texels, mean 0)."""
    n = normal.shape[0]
    sx, sy = slopes(normal)
    fx, fy = np.fft.rfftfreq(n)[None] * 2 * np.pi, np.fft.fftfreq(n)[:, None] * 2 * np.pi
    k = fx * fx + fy * fy
    k[0, 0] = 1.0
    f = (np.fft.rfft2(sx) * (-1j * fx) + np.fft.rfft2(sy) * (-1j * fy)) / k
    f[0, 0] = 0.0
    return np.fft.irfft2(f, s=(n, n)).astype(np.float32)


def agreement(height: np.ndarray, normal: np.ndarray, aspect: float = 1.0) -> dict:
    """The normal map against the slopes of the height, between 4 cycles per tile and about 5 pixels: correlation across and down (None: hardly
    any slope that way), and ``depth``: the range of height 0..1 in tile widths that gives the slopes of the normals."""
    n = height.shape[0]
    r = _radius(n)
    keep = (r >= 4) & (r < n / 5)
    f = np.fft.rfft2(height.astype(np.float64))
    fx, fy = np.fft.rfftfreq(n)[None] * 2j * np.pi, np.fft.fftfreq(n)[:, None] * 2j * np.pi
    want = [np.fft.irfft2(np.where(keep, f * k, 0), s=(n, n)) for k in (fx, fy)]
    have = [np.fft.irfft2(np.where(keep, np.fft.rfft2(s), 0), s=(n, n)) for s in slopes(normal, aspect)]
    power = [float((h * h).mean()) for h in have]
    out = {}
    for name, w, h, p in zip(("across", "down"), want, have, power):
        out[name] = None if p < 0.05 * max(sum(power), 1e-12) else _corr(w, h)
    gg = sum(float((w * w).sum()) for w in want)
    ss = sum(float((h * h).sum()) for h in have)
    out["depth"] = float(np.sqrt(ss / gg) / n) if gg > 1e-12 else None
    return out


def repeats(light: np.ndarray, limit: float = 0.9) -> int:
    """How many times the same patch shows across or down one tile (1: no exact repeat). Only the fine detail counts: rows of bricks or a
    corrugated sheet repeat in the large, but no real surface does so down to the grain."""
    n = light.shape[0]
    f = np.fft.rfft2(light)
    f[_radius(n) < n / 16] = 0
    p = np.abs(f) ** 2
    p[:, 1:-1] *= 2                          # the half of the spectrum rfft2 leaves out
    total = float(p.sum())
    if total < 1e-6 * n ** 4:
        return 1
    best = 1
    for k in (2, 3, 4, 5, 6, 8):             # how well the picture fits itself moved by a k-th of the tile, across and down
        across = float((p.sum(0) * np.cos(2 * np.pi * np.fft.rfftfreq(n) * n / k)).sum())
        down = float((p.sum(1) * np.cos(2 * np.pi * np.fft.fftfreq(n) * n / k)).sum())
        if max(across, down) > limit * total:
            best = k
    return best


def _cells(a2: np.ndarray, k: int) -> np.ndarray:
    n = a2.shape[0] // k
    return np.sqrt(a2.reshape(n, k, n, k).mean((1, 3)))


def measure(maps: dict) -> dict:
    """All numbers of one material. maps: albedo sRGB 0..1; normal unit vectors, y down; rough 0..1; height; depth (range of height 0..1 in tile
    widths) or None; aspect (height / width of the tile, default 1). Square, the same size, best a power of two (512 or more). A map that is
    missing leaves its numbers out."""
    from patina.preview import realism

    c = realism.lab(maps["albedo"]).astype(np.float32)
    n = c.shape[0]
    light = c[..., 0]
    r = _radius(n)
    fl = np.fft.rfft2(light - light.mean())
    flat_colour = float(light.std()) < 0.05
    m: dict = {"size": n}
    m["crisp_colour"] = m["static"] = None if flat_colour else crispness([fl], n)
    m["shape_colour"] = 0.0 if flat_colour else shape([np.fft.rfft2(bell(light))], n)
    m["repeats"] = repeats(light)
    old = realism.measure(maps["albedo"], 120)
    m.update({k: old[k] for k in ("faces", "lines", "variety", "contrast")})
    m["broad"] = old["patches"]
    m["one_size"] = max(old["octaves"]) / max(sum(old["octaves"]), 1e-9)
    # calm: contrast of the fine detail where there is least of it; uneven: the busiest places against the calmest
    fine = _cells(np.fft.irfft2(np.where(r >= n / 16, fl, 0), s=(n, n)) ** 2, max(n // 32, 8))
    lo, hi = np.percentile(fine, (10, 90))
    m["calm"], m["uneven"] = float(lo), float(hi / max(lo, 0.02))
    a, b = c[..., 1], c[..., 2]
    chroma = np.hypot(a, b)
    w = np.where(chroma > 3, chroma, 0)
    turn = abs(np.sum(w * np.exp(1j * np.arctan2(b, a)))) / max(float(w.sum()), 1e-6)
    m["hue_spread"] = float(np.degrees(np.sqrt(max(-2 * np.log(max(turn, 1e-6)), 0)))) if (w > 0).mean() > 0.05 else None
    if maps.get("rough") is not None:
        g = maps["rough"]
        m["gloss"] = float(g.std())
        m["crisp_gloss"] = crispness([np.fft.rfft2(g - g.mean())], n) if m["gloss"] > 0.002 else None
    if maps.get("normal") is not None:
        nm = maps["normal"]
        sx, sy = slopes(nm)
        ang = np.degrees(np.arctan(np.hypot(sx, sy)))
        m["steep"], m["middle_slope"] = (float(v) for v in np.percentile(ang, (95, 50)))
        flat = m["steep"] < 0.2
        m["crisp_relief"] = None if flat else crispness([np.fft.rfft2(sx - sx.mean()), np.fft.rfft2(sy - sy.mean())], n)
        if flat:
            m["shape_relief"] = None
        else:
            f = np.fft.rfft2(bell(rebuilt_height(nm)))
            m["shape_relief"] = shape([f * 1j * np.fft.rfftfreq(n)[None], f * 1j * np.fft.fftfreq(n)[:, None]], n)
    h = maps.get("height")
    if h is not None and maps.get("normal") is not None:
        d = maps.get("depth")
        span = float(np.ptp(h)) * (d if d else 1.0)
        m["height_flat"] = span < 1e-5
        if not m["height_flat"]:
            fit = agreement(h, maps["normal"], maps.get("aspect") or 1.0)
            if m["steep"] >= 0.2:
                m["agree_across"], m["agree_down"] = fit["across"], fit["down"]
                if d and fit["depth"]:
                    m["depth_ratio"] = d / fit["depth"]      # 1: the height is as deep as the normals show
            m["colour_follows_height"] = _corr(light, h)
            for k, a in (("colour_copies_height", light), ("gloss_copies_height", maps.get("rough"))):
                if a is not None and float(a.std()) > (0.5 if k[0] == "c" else 0.005):
                    m[k], m[k + "_at"] = link(a, h)
    return m


# --------------------------------------------------------------------------- limits


def fault_edges(faults: dict[str, list[dict]]) -> dict:
    """Where the scans with one fault each ("enlarged", "static", "noise"; measured) come nearest to the real ones, 1 in 10 left out."""
    out: dict = {k: {} for k in faults}
    for k, (side, fault) in HARD.items():
        if isinstance(fault, str):
            bad = [max(x[k], 0.01) for x in faults[fault] if x.get(k) is not None]
            out[fault][k] = round(float(np.percentile(bad, 90 if side == "low" else 10)), 4)
    return out


def limits_from(rows: list[dict], edges: dict) -> dict:
    """The limits a list of measured scans gives: {"scans": n, "hard": {name: limit}, "seen": {name: [lowest, highest]}}."""
    out: dict = {"scans": len(rows), "hard": {}, "seen": {}, "links": {}}
    for k, (side, fault) in HARD.items():
        v = [x[k] for x in rows if x.get(k) is not None]
        if v:
            edge = min(v) if side == "low" else max(v)
            out["hard"][k] = float(np.sqrt(edge * edges[fault][k])) if isinstance(fault, str) else edge * fault
    for k in RANGES:
        v = [x[k] for x in rows if x.get(k) is not None]
        if len(v) > 1:
            out["seen"][k] = [min(v), max(v)]
    for k in LINKS:
        v = [abs(x[k]) for x in rows if x.get(k) is not None]
        if len(v) > 1:
            out["links"][k] = [float(np.percentile(v, 90)), max(v)]
    return out


@lru_cache(maxsize=1)
def scans() -> dict:
    """{"faults": edges, "scans": [the numbers of each scan, with its "kind"]}"""
    d = json.loads(RANGE_FILE.read_text())
    return {"faults": d["faults"], "scans": [{"kind": r["kind"], **r["real"]} for r in d["measured"].values()]}


class UnknownKind(ValueError):
    pass


def kind_of(name: str) -> str | None:
    """The kind of a scan, by the words in the name of its folder (Asphalt_Coarse_.., Tree_Bark_..)."""
    words = name.lower()
    return next((kind for word, kind in KIND_WORDS if word in words), None)


def kinds() -> dict[str, int]:
    """The kinds of material that were scanned, with the number of scans of each."""
    out: dict[str, int] = {}
    for x in scans()["scans"]:
        out[x["kind"]] = out.get(x["kind"], 0) + 1
    return dict(sorted(out.items()))


def course_heights() -> tuple[float, float]:
    """The lowest and highest courses of the scanned brick and block walls, in cm."""
    cm = [x["course_cm"] for x in scans()["scans"] if x.get("course_cm")]
    return min(cm), max(cm)


def limits_for(kind: str | None = None) -> tuple[dict, str]:
    """(limits, what they were taken from in words). A kind with too few scans gets those of all solid surfaces, and the words say so."""
    s = scans()
    solid = [x for x in s["scans"] if x["kind"] not in NOT_SOLID]
    out = limits_from(solid, s["faults"])
    if kind is None:
        return out, f"compared with {len(solid)} scanned surfaces of all kinds"
    have = [x for x in s["scans"] if x["kind"] == kind]
    if len(have) >= MIN_SCANS:
        out["seen"] = limits_from(have, s["faults"])["seen"]
        return out, f"compared with {len(have)} scans of {kind}"
    few = f"there are only {len(have)} scans of {kind}" if len(have) > 1 else f"there is only one scan of {kind}" if have else f"there is no scan of {kind}"
    return out, f"{few}, too few for a natural range of its own ({MIN_SCANS} are needed), so it was compared with {len(solid)} scanned surfaces of all kinds"


def _range(k: str, seen: list[float], also: float | None) -> tuple[float, float]:
    lo, hi = seen if also is None else (min(seen[0], also), max(seen[1], also))
    if RANGES[k] == "lin":
        w = WIDEN * (hi - lo)
        return lo - w, hi + w
    lo, hi = np.log(max(lo, 1e-4)), np.log(max(hi, 1e-4))
    w = WIDEN * (hi - lo)
    return float(np.exp(lo - w)), float(np.exp(hi + w))


def judge(m: dict, limits: dict, ref: dict | None = None) -> tuple[list[str], list[str]]:
    """Which numbers no real surface has (each alone is a fault), and which lie outside the natural range (a fault from SOFT_FAILS on).
    ref: the numbers of a real sample of the same material; what it has too is no fault."""
    ref = ref or {}
    hard, soft = [], []
    if m.get("repeats", 1) > 1:
        hard.append("repeats")
    if m.get("height_flat") and m.get("steep", 0) >= 0.2:
        hard.append("height_flat")
    if not 0.5 < m.get("depth_ratio", 1.0) < 2.0:
        hard.append("depth_ratio")
    for k, lim in limits["hard"].items():
        if k in ("steep", "gloss", "shape_colour", "shape_relief") and ref.get(k) is not None:
            lim = min(lim, 0.7 * ref[k])                 # a sheet of water or polished metal is flat, and evenly so
        v = m.get(k)
        if v is not None and (v < lim if HARD[k][0] == "low" else v > lim):
            hard.append(k)
    for k, seen in limits["seen"].items():
        v = m.get(k)
        if v is None or k in hard:
            continue
        lo, hi = _range(k, seen, ref.get(k))
        if v < lo and k != "lines":                      # lines: nothing is too free of ruled lines
            soft.append(k + "_low")
        elif v > hi:
            soft.append(k + "_high")
    return hard, soft


# --------------------------------------------------------------------------- in words

SOFT_SAYS = {
    "calm_low": "some places hold no detail at all (contrast of the fine detail there {v:.2g}, scans {lo:.2g} to {hi:.2g}): give the calm places "
                "grain and stains of their own (fine_detail)",
    "calm_high": "there is no calm place: strong detail everywhere ({v:.2g}, scans {lo:.2g} to {hi:.2g}). Gather it in patches",
    "uneven_low": "every place is equally busy ({v:.2g} times as much detail in the busiest places as in the calmest, scans {lo:.2g} to {hi:.2g}): "
                  "gather the marks in patches",
    "uneven_high": "the detail is crowded into a few places and the rest is empty ({v:.3g} times as much in the busiest as in the calmest, scans "
                   "{lo:.2g} to {hi:.2g}): give the empty faces relief and stains of their own",
    "faces_low": "empty faces inside clean outlines (detail on the faces {v:.2f} of the average, scans {lo:.2f} to {hi:.2f}): give the faces their own "
                 "relief and stains (fine_detail, pits, chips, scan(...) detail) and let part of the joints fade out",
    "faces_high": "nothing stands out: the same small steps everywhere ({v:.2f}, scans {lo:.2f} to {hi:.2f}). Add marks with an edge: chips, cracks, stones",
    "shape_colour_low": "the colour is close to plain noise ({v:.2f}, scans {lo:.2f} to {hi:.2f}): add marks with a form of their own",
    "shape_colour_high": "clean shapes on an empty ground, like a drawing ({v:.2f}, scans {lo:.2f} to {hi:.2f}): break their edges and give the ground detail",
    "lines_high": "edges are ruled dead straight along the rows or columns of the tile ({v:.2f}, scans up to {hi:.2f}): use masonry(wear=...) instead of "
                  "bricks/tiles, and let edges be chipped",
    "variety_low": "one colour with shading (spread of colour {v:.2f}, scans {lo:.2f} to {hi:.2f}): vary hue and saturation, not only the brightness",
    "variety_high": "more colours than scans show (spread {v:.1f}, scans {lo:.1f} to {hi:.1f}): pull the tones together",
    "contrast_low": "washed out (spread of light and dark {v:.2f}, scans {lo:.1f} to {hi:.1f}): the darkest and lightest parts are missing",
    "contrast_high": "harsh light and dark (spread {v:.1f}, scans {lo:.1f} to {hi:.1f}): lower the contrast of the pattern",
    "broad_low": "it looks brand new: broad patches of dirt, damp, sun and age are missing ({v:.2f}, scans {lo:.1f} to {hi:.1f}). Add weathering of "
                 "low frequency that runs across units and joints",
    "broad_high": "the broad stains are stronger than scans show ({v:.1f}, scans {lo:.1f} to {hi:.1f}): lower their opacity",
    "one_size_low": "the detail is spread more evenly over all sizes than scans show ({v:.0%} at the strongest size, scans {lo:.0%} to {hi:.0%})",
    "one_size_high": "nearly all detail has one size ({v:.0%} of it, scans {lo:.0%} to {hi:.0%}): real material has marks of every size",
    "steep_low": "weak relief: only 5 % of the surface is steeper than {v:.1f} degrees (scans {lo:.0f} to {hi:.0f}): raise relief= or the height of the detail",
    "steep_high": "very steep relief: 5 % of the surface is steeper than {v:.0f} degrees (scans {lo:.0f} to {hi:.0f}): lower relief=",
    "gloss_low": "the roughness hardly varies (spread {v:.3f}, scans {lo:.3f} to {hi:.2f}): dirt, wear and damp change the gloss too",
    "gloss_high": "the roughness varies more than scans show (spread {v:.2f}, scans {lo:.3f} to {hi:.2f})",
    "colour_follows_height_low": "the colour gets darker exactly where the height rises ({v:.2f}, scans {lo:.2f} to {hi:.2f}): do not paint the height into the colour",
    "colour_follows_height_high": "the colour is the height map painted again ({v:.2f}, scans {lo:.2f} to {hi:.2f}): use the height only as a mask for dirt and wear",
    "hue_spread_low": "a single hue ({v:.1f} degrees of spread, scans {lo:.0f} to {hi:.0f}): real surfaces mix warmer and cooler tones",
    "hue_spread_high": "hues from all around the colour wheel ({v:.0f} degrees of spread, scans {lo:.0f} to {hi:.0f}): pull them together",
}
BLUR_FIX = ("it is blurred, or enlarged from a smaller picture, or its pattern is drawn too large for the tile. Use the picture at its full size, or add "
            "fine_detail(...) and fine relief")


def _item(check: str, message: str, value=None, ref=None) -> dict:
    r = lambda v: None if v is None else round(float(v), 4)  # noqa: E731
    return {"check": check, "reference": r(ref), "recipe": r(value), "message": message}


def _and(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def check(m: dict, limits: dict, ref: dict | None = None, same: bool = False) -> tuple[list[dict], list[str]]:
    """What is wrong with a measured material, worst first, as findings with what to do, and notes that are no faults.
    ref: the numbers of the reference; same: it shows the same layout, so recipe and reference must agree number by number."""
    ref = ref or {}
    hard, soft = judge(m, limits, ref)
    lim, out, notes = limits["hard"], [], []
    blur = [w for k, w in (("crisp_colour", "colour"), ("crisp_relief", "relief"), ("crisp_gloss", "gloss")) if k in hard]
    if same:                                             # the reference says more than the range of all scans
        soft = [k for k in soft if k.rsplit("_", 1)[0] in ("steep", "gloss", "colour_follows_height") and ref.get(k.rsplit("_", 1)[0]) is None]
        for k, w in (("crisp_colour", "colour"), ("crisp_relief", "relief"), ("crisp_gloss", "gloss")):
            if m.get(k) and ref.get(k) and m[k] < SAME[k][0] * ref[k] and w not in blur:
                blur.append(w)
    if "static" in hard:
        out.append(_item("static", "the colour is static: neighbouring pixels have nothing to do with each other. Real detail is at least a few pixels wide; "
                         "lower the frequency, or render larger and shrink", m["static"], ref.get("static")))
    noise = [w for k, w in (("shape_colour", "colour"), ("shape_relief", "relief")) if k in hard]
    if noise:
        k = "shape_colour" if noise[0] == "colour" else "shape_relief"
        out.append(_item("noise", f"the {_and(noise)} is plain noise: the same contrast everywhere, and nothing in it forms a grain, a chip or a crack "
                         f"({m[k]:.2f}, noise is 0, scans are above {lim[k]:.2f}). Build it from things: stones, flakes, cracks, fibres, marks that "
                         "gather in patches", m[k], ref.get(k)))
    if "repeats" in hard:
        n = m["repeats"]
        out.append(_item("repeats", f"the same patch shows {n} times across one tile, down to the grain: the pattern was made for a smaller tile, or its real "
                         "size is set wrong. Make it once over the whole tile", n, 1))
    if blur:
        k = "crisp_" + blur[0]
        out.append(_item("blur", f"the finest detail is missing in the {_and(blur)} (detail 2-4 pixels wide has {m[k]:.0%} of the contrast of detail twice as "
                         f"wide; {f'{ref[k]:.0%} in the reference' if ref.get(k) else f'real surfaces have more than {lim[k]:.0%}'}): {BLUR_FIX}", m[k], ref.get(k)))
    plain, flat = "gloss" in hard, "steep" in hard
    if plain and (flat or "relief" in blur):
        out.append(_item("plastic", f"it looks like plastic: the roughness is the same everywhere (about {m['gloss']:.4f} of spread) and the surface has no fine "
                         "relief. Let dirt, wear and grain change the roughness, and add height to the detail", m["gloss"], ref.get("gloss")))
    elif plain:
        out.append(_item("gloss", f"the roughness is the same everywhere (spread {m['gloss']:.4f}, scans "
                         f"{limits['seen']['gloss'][0]:.3f} and more): it shines like plastic. Let dirt, wear and grain change it", m["gloss"], ref.get("gloss")))
    if flat:
        out.append(_item("relief", f"there is hardly any relief: only 5 % of the surface is steeper than {m['steep']:.1f} degrees (real surfaces "
                         f"{limits['seen']['steep'][0]:.0f} and more; polished stone, paint and glass may be this flat). Give the detail height and raise relief=",
                         m["steep"], ref.get("steep")))
    if "height_flat" in hard:
        out.append(_item("height", "the height map is flat although the normal map shows relief: the surface cannot be displaced. Put the relief into the "
                         "height and let the normals come from it", 0, 1))
    if "depth_ratio" in hard:
        q = m["depth_ratio"]
        out.append(_item("height", f"the height is {q if q > 1 else 1 / q:.1f} times {'deeper' if q > 1 else 'shallower'} than the normal map shows: they must "
                         "describe the same relief", q, 1))
    a, d = m.get("agree_across"), m.get("agree_down")
    if {"agree_across", "agree_down"} & set(hard):
        turned = [w for v, w in ((d, "upside down (flip the green channel)"), (a, "mirrored left to right (flip the red channel)")) if v is not None and v < -0.3]
        worst = min(v for v in (a, d) if v is not None)
        if turned:
            say = f"the normal map is {' and '.join(turned)}: its slopes run against the height. A bump must be lit on the side that faces the light"
        else:
            say = (f"the normal map does not belong to the height: their slopes agree by {max(worst, 0):.0%} only (scans {2 * lim['agree_across']:.0%} and more). It is noise, or from "
                   "another material; let the normals come from the height")
        out.append(_item("normals", say, worst, 1))
    if same:
        for k, name, unit in (("steep", "relief", " degrees at the steepest 5 %"), ("gloss", "gloss", " of spread in the roughness")):
            v, r = m.get(k), ref.get(k)
            if v is None or not r or name in {f["check"] for f in out} or SAME[k][0] <= v / r <= SAME[k][1]:
                continue
            say, fix = (("weaker", "raise relief=, or the height of the detail"), ("stronger", "lower relief=")) if k == "steep" else (
                ("more even", "let dirt, wear and grain change the roughness"), ("more uneven", "pull the roughness values together"))
            word, do = say if v < r else fix
            out.append(_item(name, f"the {name} is {word} than in the reference ({v:.3g} against {r:.3g}{unit}): {do}", v, r))
    if len(soft) >= SOFT_FAILS or (same and len(soft) > 1):
        notes.append(f"the {'last ' if out else ''}{len(soft)} reasons happen to real surfaces one at a time, but not together")
        for k in soft:
            n = k.rsplit("_", 1)[0]
            lo, hi = limits["seen"][n]
            out.append(_item(n, SOFT_SAYS[k].format(v=m[n], lo=lo, hi=hi), m[n], ref.get(n)))
    elif soft:
        for k in soft:
            n = k.rsplit("_", 1)[0]
            lo, hi = limits["seen"][n]
            notes.append("no fault alone, but unusual: " + SOFT_SAYS[k].format(v=m[n], lo=lo, hi=hi))
    return out, copies(m, limits, ref) + notes


def copies(m: dict, limits: dict, ref: dict | None = None) -> list[str]:
    """Notes on colour and roughness that are the height map painted again."""
    got = {}
    for k, name in LINKS.items():
        v, (often, most) = m.get(k), limits.get("links", {}).get(k, (1.0, 1.0))
        if v is not None and abs(v) > max(often, abs((ref or {}).get(k) or 0)):
            got[name] = (abs(v), often, most, m[k + "_at"])
    if not got:
        return []
    say = _and([f"the {n} follows the height by {v:.2f} at marks 1/{round(m['size'] / at)} of the tile apart ({f'no scan is above {most:.2f}' if v > most else f'9 of 10 scans stay below {often:.2f}'})"
                for n, (v, often, most, at) in got.items()])
    return [say + ": it is the height map painted again. Let only one layer take its mask from the height or the gaps; give stains, dust, wear and gloss places of "
            "their own (weather, runs, colonies, broad fbm patches, tile_random(id) per piece)"]
