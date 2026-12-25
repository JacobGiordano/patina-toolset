"""The one thing to change next: what patina compare says at the end.

The limits come from 89 remakes of 27 game textures that a person rated (2026-12). What the liked ones have in common depends on the original:
detail at the size of single texels grows with the fine contrast of the original (concrete 4, wood chips 15; the disliked ones have a third to a
half of that; measured in the calmer third of the picture, so that joints and window bars do not count as detail), and hollows are darker than what lies high only where the original has deep dark spots (then 40 to 80 % of the brightness; concrete
and stone walls none at all). Light and dark lie where the original has them in both kinds. How strong the relief is said nothing.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

LOW, PLACE = (0.60, 0.85), (0.95, 0.84)                             # (middle of the liked, middle of the disliked)
W = np.array([0.2126, 0.7152, 0.0722], np.float32)


def _soft(a: np.ndarray, r: int) -> np.ndarray:
    """mean of a square of 2 r + 1 texels, wrapping"""
    k = 2 * r + 1
    for _ in range(2):                                              # rows, then the turned picture's rows
        n = a.shape[0]
        p = np.empty((n + k, a.shape[1]), np.float64)
        p[0] = 0
        np.cumsum(np.concatenate([a[n - r:], a, a[:r]]), 0, dtype=np.float64, out=p[1:])
        a = ((p[k:] - p[:-k]) / k).astype(np.float32).T
    return a


def _spread(a: np.ndarray, b: int) -> np.ndarray:
    """the spread inside each square of b texels"""
    n = a.shape[0] // b
    k = a[:n * b, :n * b].reshape(n, b, n, b)
    return np.sqrt(((k - k.mean((1, 3), keepdims=True)) ** 2).mean((1, 3)))


def _calm(s: np.ndarray, count: np.ndarray) -> float:
    """the spread in the calmer third of the picture: joints, window bars and other hard edges do not count"""
    return float(np.percentile(s[count] if s.shape == count.shape else s, 30))


def _hex(c) -> str:
    return "#" + "".join(f"{int(np.clip(v, 0, 255) + 0.5):02x}" for v in c)


def missing(o: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """What to multiply the albedo by so that y looks like o (both RGB as stored, 0 to 255, equally small), and the factor the average alone asks for.
    A colour that is right already stays: where the light places match and only the average is darker, there is too much shadow or dirt, and a lighter
    paint would be wrong. So the brightness follows whichever of light places (the 85th percentile; for a picture that is too light the 15th) and
    average needs less, and the tint moves by a fifth at most."""
    lin = lambda c: (np.maximum(c, 1) / 255) ** 2.2
    a, b = lin(o.reshape(-1, 3).mean(0)), lin(y.reshape(-1, 3).mean(0))
    mean = float((a @ W) / (b @ W))
    q = 85 if mean > 1 else 15
    edge = float(lin(np.percentile(o @ W, q)) / lin(np.percentile(y @ W, q)))
    f = mean if abs(np.log(mean)) < abs(np.log(edge)) else edge
    if (mean - 1) * (f - 1) < 0:
        f = 1.0
    tint = a / b / mean
    return f * np.clip(tint, 0.83, 1.2), mean


def look(original: np.ndarray, plain: np.ndarray, height: np.ndarray) -> dict:
    """The measured values. original, plain: 8 bit RGB as stored; height: any scale."""
    small = lambda a, n: np.asarray(Image.fromarray(a).resize((n, n), Image.Resampling.BOX), np.float32)
    o, y = small(original, 256), small(plain, 256)
    A, B = (v.reshape(8, 32, 8, 32, 3).mean((1, 3)) @ W for v in (o, y))
    v = plain.astype(np.float32) @ W
    n = max(v.shape[0] // 2048, 1)
    if n > 1:                                                       # at 4096 a texel is half as large: judged at the size it is seen
        v, height = v[::n, ::n], height[::n, ::n]
    halve = lambda a: a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean((1, 3))
    h, u = halve(height.astype(np.float32)), halve(v)               # hollows are larger than a texel: half the size is enough and four times as fast
    # the lowest places of the neighbourhood, not of the picture: a slope from top to bottom is no hollow
    near = h - _soft(h, max(h.shape[0] // 24, 4))
    low = near < np.percentile(near, 12)
    steep = float(np.ptp(np.percentile(near, (2, 98))))
    first = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if a.std() > 1e-3 and b.std() > 1e-3 else 1.0
    g = o @ W                                                       # the original's own fine contrast, and how dark its dark spots are
    spots, dark = (float(np.percentile(k - _soft(k, 10), 4) / max(k.mean(), 1)) for k in (g, y @ W))
    fine = _spread(g - _soft(g, 1), 8)
    there = fine > 0.4                                              # where the original is one flat colour (a hole, nothing at all) no detail is missing
    there = there if there.mean() > 0.1 else np.ones_like(there)
    factor, average = missing(o, y)
    return {"low": float(u[low].mean() / max(u[~low].mean(), 1e-3)) if steep > 1e-4 else 1.0, "relief": steep, "fine": _calm(_spread(v - _soft(v, 2), max(v.shape[0] // 32, 4)), there),
            "want": 3 + 0.65 * _calm(fine, there), "spots": spots, "dark_spots": dark, "place": first(A, B),
            "fields": (A, B), "mean": (o.mean((0, 1)), y.mean((0, 1))), "factor": factor, "average": average,
            "dark": _hex(np.percentile(o.reshape(-1, 3), 4, axis=0) * 0.75), "spread": (float(A.std()), float(B.std()))}


def next_step(m: dict, recipe: str = "", before: dict | None = None) -> list[str]:
    """One concrete change, the one that helps most, with the line to write; then what else is off, in a few words. m: what look() measured. recipe: its
    text, so that nothing is proposed that it does already. before: what was said about this picture earlier and how it stood then ({kind: value}); it is
    brought up to date. An advice that was given and changed nothing goes to the end: it was tried, or it does not fit."""
    far = lambda v, lim: (v - lim[0]) / (lim[1] - lim[0])           # 0 = like the liked ones, 1 = like the disliked ones
    o, y = m["mean"]
    A, B = m["fields"]
    tone = "m_tone" in "\n".join(line.partition("# ")[0] for line in recipe.splitlines())
    found = []                                                      # (how much it matters, kind, how far off, what is seen, what to do)
    off = float(np.abs(o - y).max())
    if off > 9:
        f, much = m["factor"], m["average"]
        if abs(np.log(much)) > 0.25 and abs(np.log(float(f @ W))) < 0.4 * abs(np.log(much)):
            found.append((off / 14, "average", off, f"the average is {off:.0f} of 255 too {'dark' if much > 1 else 'light'}, but the {'light' if much > 1 else 'dark'} places already have the right colour",
                          "leave the colours and give less room to what is dark: thinner and less black gaps, less dirt and damp, smaller holes" if much > 1 else
                          "leave the colours and give more room to what is dark: deeper gaps, more dirt in the hollows, larger worn places"))
        else:
            found.append((off / 14, "colour", off, f"the colours are off by {off:.0f} of 255", f"multiply the finished albedo by rgb({f[0]:.2f}, {f[1]:.2f}, {f[2]:.2f}), as it stands here"))
    have = m.get("dark_spots", 0.0) / min(m["spots"], -1e-3)        # the share of the original's dark places that is there already, wherever they lie
    if m["relief"] > 1e-4 and m["spots"] < -0.45 and far(m["low"], LOW) > 0.6 and have < 0.62:
        found.append((1.1 * far(m["low"], LOW), "hollows", 1 - have, f"dark places are missing: the darkest spots of the original are {-100 * m['spots']:.0f} % darker than what is around them, "
                                                                     f"yours {-100 * m.get('dark_spots', 0.0):.0f} %, and your hollows are {100 * m['low']:.0f} % as bright as what lies high",
                      "if they are gaps and hollows, let dirt settle in them, as a layer of its own that finds the low places by itself:\n"
                      "    layers=[layer(\"dirt\", surface(albedo=\"" + m["dark"] + "\" * (0.5 + fine_detail(size=0.004, seed=91).tone), roughness=0.95,\n"
                      "        height=0.3 * fbm(freq=6, octaves=6, seed=92)), height=height_max(covers=0.12), small=True)]\n"
                      "  if they are things of their own (holes, stains, scratches), draw those"))
    less = 1 - m["fine"] / m["want"]
    if less > 0.4:
        found.append((1.6 * less, "smooth", less, f"it is smooth up close: detail {m['fine']:.0f}, for this original about {m['want']:.0f} looks right",
                      f"multiply the albedo by (1 + {min(0.1 * m['want'], 1.4):.1f} * (d.tone - 0.5)) with d = fine_detail(size=0.004, specks=0.7, pits=0.4, vary=0.8), and add 0.04 * d.height to the height"))
    if far(m["place"], PLACE) > 0.55 and m["spread"][0] > 8:
        found.append((0.95 * far(m["place"], PLACE), "place", 1 - m["place"], "light and dark are not where the original has them",
                      "the recipe takes the brightness from m_tone already, so something on top covers it: multiply it into the finished albedo (all pieces, dirt and soil included), "
                      "not only into one of them" if tone else "multiply the albedo by (m_tone / m_mean); both names are in the file that patina measure writes"))
    elif m["spread"][0] > 6 and m["spread"][1] < 0.7 * m["spread"][0]:
        power = f"(m_tone / m_mean).pow({min(m['spread'][0] / max(m['spread'][1], 1), 2.5):.1f})"
        found.append((0.8, "spread", 1 - m["spread"][1] / m["spread"][0], f"the large areas are too alike (spread {m['spread'][1]:.0f}, original {m['spread'][0]:.0f})",
                      f"raise the power of m_tone in the recipe: {power}" if tone else f"multiply the albedo by {power}"))
    found.sort(key=lambda t: -t[0])
    before = {} if before is None else before
    stuck = [t for t in found if t[1] in before and t[2] > 0.85 * before[t[1]]]
    fresh = [t for t in found if t not in stuck]
    if fresh:
        before[fresh[0][1]] = fresh[0][2]
    look_at = "Look at the cut at full size: does every piece differ from its neighbours, are edges broken and not round, does anything repeat?"
    if not found:
        return ["NEXT: the numbers fit. " + look_at]
    out = [f"NEXT: {fresh[0][3]}. To do: {fresh[0][4]}" if fresh else "NEXT: nothing new by the numbers. " + look_at]
    if len(fresh) > 1:
        out.append("then: " + "; ".join(t[3] for t in fresh[1:]))
    if stuck:
        out.append("still as before (leave it if it does not fit this picture): " + "; ".join(t[3] for t in stuck))
    return out
