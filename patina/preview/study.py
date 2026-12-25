"""Reads a set of maps the way a texture artist does: what is each part of the surface shaped like, and what does that shape do to the
colour and the gloss?

``study(maps, tile)`` splits the surface into its two parts (brick and mortar, stones and soil, paint and rust) by colour, height and
gloss together; when they are all one colour (painted bricks, buttoned leather), by the net of joints that shows in the relief alone. A
surface of one kind (sand, cloth) stays whole. Then it measures inside every part and across the border between them:

- border:  height, colour and gloss from the middle of one part, over the border, to the middle of the other. This is the cross-section:
           a joint that sinks as a U, a worn arris, a dark rim, dirt that thins out.
- detail:  for every size of detail, how strong it is in the relief, the colour and the gloss, whether it is holes or bumps, whether it runs
           in one direction.
- follows: for every size of detail, what the lowest and the highest places do to the colour and the gloss.
- far:     what is left from a distance: patches far larger than a joint or a thread, in the colour, the relief and the share of the parts.
- pieces:  how much one brick differs from the next in height, tilt, lightness and hue.

patina/preview/study_report.py puts it in words, ranks what differs between two studies and says what to do about it.

Lengths are in mm, lightness in L* and colour in Lab, so 1 is just visible.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SIZE = 2048
REACH = 48                                # pixels: how far from a border is still measured
STEPS = 12                                # points of a cross-section on either side
TWO_PARTS = 0.74                          # share of the spread between the halves of a split; a bell curve cut in two gives 0.64
LOW, HIGH = 0.06, 0.94                    # the lowest and highest places of a size of detail
# Joints that show in the relief alone: (share of the area, share of it in one connected net, depth against the grain of the faces). The
# scans with such joints have 0.07-0.14, 0.57-1.0 and 8-10.5; of the 16 others none comes near in all three (bark, stones, sand, cloth).
JOINTS = ((0.03, 0.25), 0.5, 7.0)
TOLD = ("lightness", "how red they are", "how yellow they are", "height", "gloss")


# ---------------------------------------------------------------- helpers

_POOL: ThreadPoolExecutor | None = None


def _each(f, items) -> list:
    """f of every item, on several cores: numpy works outside the lock. f must not call _each itself."""
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(min(8, os.cpu_count() or 1), "study")
    return list(_POOL.map(f, items))


def _strips(n: int, size: int = 256) -> list[slice]:
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


def _freq(n):
    return np.fft.fftfreq(n)[:, None] ** 2 + np.fft.rfftfreq(n)[None] ** 2


def blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gauss, wrapping at the edges."""
    if sigma <= 0:
        return a
    g = np.exp(-2 * (np.pi * sigma) ** 2 * _freq(a.shape[0])).astype(np.float32)
    return np.fft.irfft2(np.fft.rfft2(a) * g, s=a.shape).astype(np.float32)


def inside_blur(a: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    """The mean round about, of the places in the mask m alone."""
    return blur(a * m, sigma) / np.maximum(blur(m, sigma), 1e-3)


def lab(lin: np.ndarray) -> np.ndarray:
    return np.concatenate(_each(lambda s: _lab(lin[s]), _strips(lin.shape[0])))


def _lab(lin: np.ndarray) -> np.ndarray:
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], np.float32)
    x = np.maximum(lin, 0) @ m.T / np.array([0.9505, 1.0, 1.089], np.float32)
    f = np.where(x > 0.008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1).astype(np.float32)


def nearest(m: np.ndarray, reach: int = REACH) -> tuple[np.ndarray, np.ndarray]:
    """(distance to the nearest place of the mask in pixels, its flat index); reach + 1 where there is none within reach."""
    n, big = m.shape[0], 4 * reach
    s, g2 = np.empty(m.shape, np.int16), np.empty(m.shape, np.float32)
    best, dx = np.empty(m.shape, np.float32), np.zeros(m.shape, np.int16)
    y = np.arange(n, dtype=np.int32)[:, None]
    yy = np.arange(3 * n, dtype=np.int32)[:, None]

    def columns(x):                                           # up and down: the last and the next place of the mask in the column, wrapping
        thrice = np.concatenate([m[:, x]] * 3)
        above = np.maximum.accumulate(np.where(thrice, yy, -big * n), 0)[n:2 * n] - n
        below = np.minimum.accumulate(np.where(thrice, yy, big * n)[::-1], 0)[::-1][n:2 * n] - n
        up, dn = np.minimum(y - above, big), np.minimum(below - y, big)
        s[:, x] = np.where(up <= dn, -up, dn)
        g2[:, x] = np.minimum(up, dn).astype(np.float32) ** 2

    def rows(r):                                              # then sideways
        g, b, d = g2[r], best[r], dx[r]
        wide = np.concatenate([g[:, -reach:], g, g[:, :reach]], 1)
        b[:] = g
        for k in sorted(range(-reach, reach + 1), key=abs)[1:]:
            c = wide[:, reach + k:reach + k + n] + np.float32(k * k)
            w = c < b
            np.copyto(b, c, where=w)
            np.copyto(d, np.int16(k), where=w)

    _each(columns, _strips(n))
    _each(rows, _strips(n, 64))
    x2 = (np.arange(n, dtype=np.int32)[None] + dx) % n
    y2 = (y + s[y, x2]) % n
    d = np.sqrt(best)
    return np.where(d > reach, np.float32(reach + 1), d), y2 * n + x2


def label(m: np.ndarray) -> np.ndarray:
    """Number of the connected piece at every place of the mask (wrapping), 0 outside."""
    n = m.shape[0]
    ids = np.where(m, np.arange(1, n * n + 1).reshape(n, n), 0)
    while True:
        a = ids
        for ax in (0, 1):
            for s in (1, -1):
                b = np.roll(a, s, ax)
                a = np.where(m & (b > a), b, a)
        # jump: the piece of my number is the number that stands there now
        flat = np.concatenate([[0], a.ravel()])
        a = np.where(m, flat[a], 0)
        a = np.where(m, np.maximum(a, flat[a]), 0)
        if np.array_equal(a, ids):
            return ids
        ids = a


# ---------------------------------------------------------------- the parts of the surface

def _split(f: np.ndarray) -> tuple[float, np.ndarray, float]:
    """Best cut of the rows of f (places x properties) in two: (share of the spread between the halves, direction, threshold)."""
    best = (0.0, np.zeros(f.shape[1]), 0.0)
    for k in range(f.shape[1]):
        w = np.eye(f.shape[1])[k]
        for _ in range(12):
            v = f @ w
            q, t = _otsu(v)
            one = v > t
            if not 0.03 < one.mean() < 0.97:
                break
            if q > best[0]:
                best = (q, w, t)
            c = 0.5 * (np.cov(f[one].T) + np.cov(f[~one].T)) + 0.02 * np.eye(f.shape[1])
            nw = np.linalg.solve(c, f[one].mean(0) - f[~one].mean(0))
            nw = nw / np.linalg.norm(nw)
            if np.abs(nw - w).max() < 1e-3:
                break
            w = nw
    return best


def _otsu(v: np.ndarray) -> tuple[float, float]:
    h, e = np.histogram(v, 256)
    c = 0.5 * (e[1:] + e[:-1])
    p = h / h.sum()
    w = np.cumsum(p)
    m = np.cumsum(p * c)
    b = (m[-1] * w - m) ** 2 / np.maximum(w * (1 - w), 1e-9)
    i = int(np.argmax(b))
    return float(b[i] / max(v.var(), 1e-12)), float(e[i + 1])


def _properties(m: dict) -> np.ndarray:
    n = m["height"].shape[0]
    s = max(n / 700, 1.0)
    c = np.stack([blur(m["lab"][..., k], s) for k in range(3)], -1)
    h = blur(m["height"], s) - blur(m["height"], n / 22)
    r = blur(m["rough"], s)
    f = np.concatenate([c, h[..., None], r[..., None]], -1)
    f = f - f.reshape(-1, 5).mean(0)
    return f / np.maximum(f.reshape(-1, 5).std(0), np.array([1.0, 1.0, 1.0, 1e-4, 0.005]))


def _extreme(a: np.ndarray, r: int, f) -> np.ndarray:
    """Largest or smallest value within r places, wrapping."""
    for ax in (0, 1):
        b = np.concatenate([np.take(a, range(-r, 0), ax), a, np.take(a, range(r), ax)], ax)
        a = f(np.lib.stride_tricks.sliding_window_view(b, 2 * r + 1, ax), -1)
    return a


def joints(height: np.ndarray) -> np.ndarray | None:
    """Mask of the joints of a surface that show in its relief alone, None when it has none: every narrow low place is filled level with
    what is beside it, and the filled places are one deep connected net."""
    n = height.shape[0]
    k = max(n // 512, 1)
    small = blur(height, 0.8 * k)[::k, ::k]
    best = None
    for r in (6, 12, 20):
        filled = _extreme(_extreme(small, r, np.max), r, np.min)
        v = filled - small
        q, t = _otsu(v)
        low = v > t
        share = float(low.mean())
        if not JOINTS[0][0] <= share <= JOINTS[0][1]:
            continue
        net = np.unique(label(low)[low], return_counts=True)[1].max() / low.sum()
        if net >= JOINTS[1] and v[low].mean() >= JOINTS[2] * v[~low].std() and (best is None or q > best[0]):
            best = (q, filled, t)
    if best is None:
        return None
    full = blur(np.repeat(np.repeat(best[1], k, 0), k, 1), k) if k > 1 else best[1]
    return full - blur(height, 0.8 * k) > best[2]


def _step(m: dict, f_rel: np.ndarray, one: np.ndarray) -> np.ndarray:
    """What changes from the one part to the other: L, a, b, height (mm), gloss (x 25), each about as visible as 1 L*."""
    two = ~one
    return np.array([*(m["lab"][one].mean(0) - m["lab"][two].mean(0)), f_rel[one].mean() - f_rel[two].mean(),
                     25 * (m["rough"][one].mean() - m["rough"][two].mean())])


def split_parts(m: dict, like: dict | None = None) -> tuple[list[np.ndarray], dict]:
    """(masks of the parts, how they were found): the part that stands higher first, one mask when the surface is of one kind.
    like: how the surface was split that this one is to be compared with; then the same two parts are looked for, in the same order."""
    n = m["height"].shape[0]
    rel = m["height"] - blur(m["height"], n / 22)
    whole = [np.ones((n, n), bool)]
    f = _properties(m)
    few = f[::4, ::4].reshape(-1, 5).astype(np.float64)
    q, w, t = _split(few)
    how = {"by": None, "clear": q}
    found = []
    if q >= TWO_PARTS:
        found.append((q, w, t))
    if like is not None:
        if like["by"] is None:
            return whole, {**how, "extra": q >= TWO_PARTS}
        if like["by"] == "kind":                              # the same direction as over there, cut where it falls in two here
            q2, t2 = _otsu(few @ like["cut"][0])
            if q2 >= TWO_PARTS - 0.04:
                found.append((q2, like["cut"][0], t2))
    options = []
    for q, w, t in found:
        one = blur((f @ w.astype(np.float32) > t).astype(np.float32), max(n / 1000, 1.0)) > 0.5
        if 0.02 < one.mean() < 0.98:
            v = f[::4, ::4].reshape(-1, 5)
            s = one[::4, ::4].ravel()
            part = np.abs(w * (v[s].mean(0) - v[~s].mean(0)))
            options.append((one, {"by": "kind", "clear": q, "cut": (w, t), "told": part / part.sum()}))
    if not options or (like is not None and like["by"] == "joints"):
        low = joints(m["height"])
        if low is not None:
            options.append((~low, {"by": "joints", "clear": how["clear"], "told": np.array([0, 0, 0, 1.0, 0])}))
    if not options:
        return whole, how
    if like is None:
        one, how = options[0]
        if rel[one].mean() < rel[~one].mean():
            one = ~one
    else:
        turned = [(o if s > 0 else ~o, h, float(np.linalg.norm(s * _step(m, rel, o) - like["step"]))) for o, h in options for s in (1, -1)]
        one, how, _ = min(turned, key=lambda x: x[2])
    return [one, ~one], {**how, "step": _step(m, rel, one)}


# ---------------------------------------------------------------- measures

def _names(k: int) -> list[str]:
    return ["whole"] if k == 1 else ["high", "low"]


def _quarters(n: int):
    h = n // 2
    return [np.s_[a:a + h, b:b + h] for a in (0, h) for b in (0, h)]


def _curves(v: dict, key: np.ndarray, use: np.ndarray, bins: int) -> dict:
    """Mean of every map of v for each bin of key: whole tile first, then the four quarters."""
    out = {}
    for name, a in v.items():
        rows = []
        for q in [np.s_[:, :]] + _quarters(key.shape[0]):
            k, u = key[q][use[q]], a[q][use[q]]
            c = np.bincount(k, minlength=bins).astype(float)
            ok = c > 40
            v = np.bincount(k, u, minlength=bins) / np.maximum(c, 1)
            rows.append(np.interp(np.arange(bins), np.flatnonzero(ok), v[ok]) if ok.any() else np.full(bins, np.nan))      # a narrow joint has no place in some bins
        out[name] = np.array(rows)
    return out


def _length(mask: np.ndarray) -> float:
    """Length of the outline of a mask, in its pixels: from the slope of a slightly softened mask, so that stairs do not count."""
    s = blur(mask.astype(np.float32), 1.0)
    gy, gx = np.roll(s, -1, 0) - np.roll(s, 1, 0), np.roll(s, -1, 1) - np.roll(s, 1, 1)
    return float(0.5 * np.hypot(gx, gy).sum())


def outline(high: np.ndarray, px: float, width: float) -> list[tuple[float, float]]:
    """How ragged the outline is: (size of the bends in mm, how much longer the outline gets by them, 0.1 = 10 %)."""
    a, out, last = high.astype(np.float32), [], None
    for s in (1.5, 3, 6, 12):                                # pixels: bends smaller than this are gone
        if last and 4 * s * px > 0.7 * width:                 # as wide as the low part itself: it closes up
            break
        n = _length(blur(a, s) > 0.5)
        if last:
            out.append((4 * s * px, last / max(n, 1e-6) - 1))
        last = n
    return out


def soft(m: dict, high: np.ndarray, out_d: np.ndarray, in_d: np.ndarray, half: float, px: float) -> float:
    """Width in mm of the band in which the colour changes from one part to the other: 80 % of the step. half: pixels from the border to the
    middle of the low part; what happens there is shading and not the border."""
    r = int(np.clip(round(0.7 * half), 5, 20))
    d = np.where(high, 0.5 - in_d, out_d - 0.5)
    use = np.abs(d) < r
    k = (d[use] + r).astype(int)
    c = np.bincount(k, minlength=2 * r).astype(float)
    prof = np.stack([np.bincount(k, m["lab"][..., i][use], minlength=2 * r) / np.maximum(c, 1) for i in range(3)], -1)
    n = max(r // 4, 2)
    step = prof[-n:].mean(0) - prof[:n].mean(0)
    if np.linalg.norm(step) < 1:
        return 0.0
    v = np.maximum.accumulate((prof - prof[:n].mean(0)) @ step / (step @ step))
    x = np.interp([0.1, 0.9], v + np.arange(2 * r) * 1e-6, np.arange(2 * r))
    return float((x[1] - x[0]) * px)


def border(m: dict, high: np.ndarray, px: float) -> dict:
    """Cross-section from the middle of the high part over the border to the middle of the low one."""
    out_d, at = nearest(high)                                 # of the low part: how far from the high one, and from which place of it
    in_d, _ = nearest(~high)
    core = (in_d > 3) & (in_d <= REACH)
    face = inside_blur(m["height"], core.astype(np.float32), 6)               # level of the high part just inside its edge
    look = {"L": m["lab"][..., 0], "a": m["lab"][..., 1], "b": m["lab"][..., 2], "rough": m["rough"]}
    ref = {k: inside_blur(a, core.astype(np.float32), 6) for k, a in look.items()}
    flat = lambda a: a.ravel()[at]                            # noqa: E731
    low = ~high & (out_d <= REACH)
    # how wide the low part is here: the largest distance round about, looked for no further away than the middle of a typical place
    # (the distances in a strip run evenly from 0 to its half width: twice their median), or a crossing passes for a wide joint
    half = np.where(low, out_d, 0)
    look_for = int(np.clip(round(2 * float(np.median(out_d[~high]))) if low.any() else 1, 3, REACH))
    for ax in (0, 1):
        left, s = look_for, 1
        while left > 0:
            s = min(s, left)
            half = np.maximum(half, np.maximum(np.roll(half, s, ax), np.roll(half, -s, ax)))
            left, s = left - s, 2 * s
    ok = low & (half >= 3)
    wide = float(np.median(half[ok])) if ok.sum() > 500 else 0.0
    half = np.minimum(half, REACH)
    # its width is read along its middle lines (further from the high part than what lies 3 pixels to either side), where crossings are few
    middle = low & np.any([out_d - np.maximum(np.roll(out_d, 3, ax), np.roll(out_d, -3, ax)) > 1.5 for ax in (0, 1)], 0)
    if wide < 0.95 * REACH and middle.sum() > 200:
        wide = min(wide, float(np.median(out_d[middle])))
    width = 2 * px * min(wide, REACH)
    res = {"width": width, "open": wide >= 0.95 * REACH, "outline": outline(high, px, np.inf if wide >= 0.95 * REACH else width),
           "soft": soft(m, high, out_d, in_d, wide, px)}
    if ok.sum() < 500:
        return res
    u = np.clip((out_d - 0.5) / np.maximum(half - 0.5, 1) * STEPS, 0, STEPS - 1).astype(int)
    v = {"height": m["height"] - flat(face)}
    v.update({k: a - flat(ref[k]) for k, a in look.items()})
    res["low"] = _curves(v, u, ok, STEPS)
    mid = ok & (u >= STEPS - 3)
    res["reach"] = 0.5 * width
    res["depth_spread"] = float(np.subtract(*np.percentile(v["height"][mid], [85, 15])))
    # the same way into the high part
    r = max(int(round(width / px / 2)), 6)
    edge = high & (in_d <= r)
    k = np.clip((in_d - 0.5) / r * STEPS, 0, STEPS - 1).astype(int)
    v = {"height": m["height"] - face}
    v.update({k2: a - ref[k2] for k2, a in look.items()})
    res["high"] = _curves(v, k, edge, STEPS)
    return res


LOOK = ("height", "L", "a", "b", "rough")


def _half(a: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Both at half the size: means of 2 x 2 places, of those in the mask alone."""
    box = lambda x: 0.25 * (x[::2, ::2] + x[1::2, ::2] + x[::2, 1::2] + x[1::2, 1::2])                # noqa: E731
    w = box(m)
    return box(a * m) / np.maximum(w, 1e-3), w


def detail(m: dict, part: np.ndarray, sizes: list[tuple[float, float]], px: float) -> list[dict]:
    """For every size of detail (mm): how strong it is, holes or bumps, its direction, and what it does to colour and gloss.
    Every row holds the whole tile first, then its four quarters."""
    mask = np.ones(part.shape, np.float32) if part.all() else (nearest(~part, 6)[0] > 3).astype(np.float32)
    maps = {"height": m["height"], "L": m["lab"][..., 0], "a": m["lab"][..., 1], "b": m["lab"][..., 2], "rough": m["rough"]}
    prev, rows, first = None, [], px
    for lo, hi in sizes:
        if lo < 2.9 * first:                                  # finer than these maps can show
            rows.append({"size": (lo, hi), "empty": True})
            continue
        while lo / px >= 6 and mask.shape[0] > 128:           # big detail needs no fine grid
            src = maps if prev is None else prev
            half = dict(zip(src, _each(lambda a: _half(a, mask), src.values())))         # noqa: B023
            mask, px = half["height"][1], 2 * px
            if prev is None:
                maps = {k: a for k, (a, _) in half.items()}
            else:
                prev = {k: a for k, (a, _) in half.items()}
        near, wide = blur(mask, lo / px / 5), blur(mask, hi / px / 5)
        if prev is None:
            prev = dict(zip(maps, _each(lambda a: blur(a * mask, lo / px / 5) / np.maximum(near, 1e-3), maps.values())))       # noqa: B023
        nxt = dict(zip(prev, _each(lambda a: blur(a * mask, hi / px / 5) / np.maximum(wide, 1e-3), prev.values())))            # noqa: B023
        band = {k: prev[k] - nxt[k] for k in LOOK}
        prev = nxt
        use = (mask > 0.5) & (wide > 0.6)
        if use.sum() < 1500:
            rows.append({"size": (lo, hi), "empty": True})
            continue
        n = use.shape[0]
        v = {k: a[use] for k, a in band.items()}
        half = np.arange(n) >= n // 2
        quarter = (2 * half[:, None] + half[None]).astype(np.int64) * np.ones((n, n), np.int64)
        quarter = quarter[use]
        h = v["height"]
        gx, gy = (np.roll(band["height"], -1, ax) - np.roll(band["height"], 1, ax) for ax in (1, 0))
        xx, yy, xy = float((gx[use] ** 2).mean()), float((gy[use] ** 2).mean()), float((gx[use] * gy[use]).mean())
        t = np.quantile(h[::5], [LOW, 0.35, 0.65, HIGH])
        zone = np.select([h < t[0], h > t[3], (h > t[1]) & (h < t[2])], [0, 1, 2], 3)
        count = np.bincount(4 * quarter + zone, minlength=16).reshape(4, 4).astype(float)
        follows = {"low": {}, "high": {}}
        for k, a in v.items():
            s = np.bincount(4 * quarter + zone, a, minlength=16).reshape(4, 4)
            c = np.concatenate([count.sum(0)[None], count])
            mean = np.where(c > 40, np.concatenate([s.sum(0)[None], s]) / np.maximum(c, 1), np.nan)
            follows["low"][k], follows["high"][k] = mean[:, 0] - mean[:, 2], mean[:, 1] - mean[:, 2]
        rows.append({"size": (lo, hi), "along": float(np.hypot(xx - yy, 2 * xy) / max(xx + yy, 1e-12)),
                     "angle": float(np.degrees(0.5 * np.arctan2(2 * xy, xx - yy)) + 90) % 180, "follows": follows,
                     "slope": float(np.sqrt(0.5 * (xx + yy)) / (2 * px)),
                     "strength": {k: _moment(a, quarter, 2) for k, a in v.items()}, "holes": _moment(h, quarter, 3)})
    return rows


def far(m: dict, low: np.ndarray, n: int, full: float) -> list[dict]:
    """Strength of patches of 1/32 to 1/4 of the tile, over both parts at once; "share" is how much of the place is the low part.
    L, a, b: all together, as the eye sees it. "own L" and so on count from the mean of their part: stains alone, without the pattern."""
    maps = {"height": m["height"], "share": low.astype(np.float32)}
    for i, c in enumerate(("L", "a", "b")):
        v = m["lab"][..., i]
        maps[c] = v
        maps["own " + c] = v - np.where(low, v[low].mean(), v[~low].mean()).astype(np.float32)
    k = max(n // 256, 1)                                      # patches this big need no fine grid
    small = {c: a[:n // k * k, :n // k * k].reshape(n // k, k, n // k, k).mean((1, 3)) for c, a in maps.items()}
    q = n // k
    half = np.arange(q) >= q // 2
    quarter = ((2 * half[:, None] + half[None]).astype(np.int64) * np.ones((q, q), np.int64)).ravel()
    rows = []
    for s in (1 / 32, 1 / 16, 1 / 8):
        band = {c: blur(a, s * q / 5) - blur(a, 2 * s * q / 5) for c, a in small.items()}
        gx, gy = (np.roll(band["own L"], -1, ax) - np.roll(band["own L"], 1, ax) for ax in (1, 0))
        xx, yy, xy = (np.concatenate([[v.mean()], np.bincount(quarter, v.ravel()) / np.bincount(quarter)]) for v in (gx * gx, gy * gy, gx * gy))
        rows.append({"size": (s * full, 2 * s * full), "strength": {c: _moment(a.ravel(), quarter, 2) for c, a in band.items()},
                     "bands": np.hypot(xx - yy, 2 * xy) / np.maximum(xx + yy, 1e-12),
                     "angle": float(np.degrees(0.5 * np.arctan2(2 * xy[0], xx[0] - yy[0])) + 90) % 180})
    return rows


def _moment(a: np.ndarray, quarter: np.ndarray, k: int) -> np.ndarray:
    """Spread (k = 2) or lopsidedness (k = 3) of the values: whole tile, then the quarters."""
    out = []
    for s in [np.s_[:]] + [quarter == q for q in range(4)]:
        x = a[s]
        if x.size < 300:
            out.append(np.nan)
            continue
        x = x - x.mean()
        out.append(float(x.std()) if k == 2 else float((x ** 3).mean() / max(float((x ** 2).mean()) ** 1.5, 1e-12)))
    return np.array(out)


def pieces(m: dict, part: np.ndarray, px: float) -> dict | None:
    """How one piece of a part differs from the next: medians over the pieces, 85 % minus 15 %."""
    n = part.shape[0]
    k = n // 512 if n > 512 else 1
    d, _ = nearest(~part, 6 * k)
    ids = label((d > 1.5 * k)[::k, ::k])
    u, inv, cnt = np.unique(ids, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    keep = (u > 0) & (cnt > 0.0006 * ids.size) & (cnt < 0.2 * ids.size)
    if keep.sum() < 6 or cnt[keep].sum() < 0.35 * cnt[u > 0].sum():
        return None
    small = {"height": m["height"], "L": m["lab"][..., 0], "a": m["lab"][..., 1], "b": m["lab"][..., 2], "rough": m["rough"]}
    small["height"] = small["height"] - blur(small["height"], n / 9)
    out = {"count": int(keep.sum())}
    for name, a in small.items():
        a = blur(a, k)[::k, ::k].ravel()
        mean = np.bincount(inv, a) / cnt
        out[name] = float(np.subtract(*np.percentile(mean[keep], [85, 15])))
        out[f"{name}_inside"] = float(np.median(np.sqrt(np.maximum(np.bincount(inv, a * a) / cnt - mean ** 2, 0))[keep]))
    return out


def study(maps: dict, tile: float, like: dict | None = None) -> dict:
    """maps: linear albedo, rough, height (0..1) with depth (fraction of the tile width); tile: real width in m.
    like: the study this one will be compared with: the same parts and the same sizes of detail are measured."""
    n = maps["height"].shape[0]
    px = tile * 1000 / n
    relief = float(maps["depth"]) * tile * 1000
    m = {"height": (np.asarray(maps["height"], np.float32) - float(np.mean(maps["height"]))) * relief,
         "rough": np.asarray(maps["rough"], np.float32), "lab": lab(np.asarray(maps["albedo"], np.float32))}
    masks, how = split_parts(m, like and like["how"])
    sizes, lo = [], 3 * px
    while lo * 2 <= tile * 1000 / 6:
        sizes.append((lo, 2 * lo))
        lo *= 2
    if like:
        sizes = like["sizes"]
    out = {"tile": tile, "px": px, "relief": relief, "how": how, "sizes": sizes, "parts": {}, "border": None, "far": [], "masks": masks}
    for name, mask in zip(_names(len(masks)), masks):
        out["parts"][name] = {"share": float(mask.mean()), "lab": m["lab"][mask].mean(0), "rough": float(m["rough"][mask].mean()),
                              "detail": detail(m, mask, sizes, px), "pieces": pieces(m, mask, px) if len(masks) > 1 else None}
    if len(masks) > 1:
        out["border"] = border(m, masks[0], px)
        out["far"] = far(m, masks[1], n, tile * 1000)
    return out


# ---------------------------------------------------------------- where the maps come from

def linear(a: np.ndarray) -> np.ndarray:
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4).astype(np.float32)


def scan_maps(folder, size: int = SIZE) -> tuple[dict, float]:
    """(maps, real width in m) of a scan folder as scan() reads it. Raises scan.ScanError when something is missing."""
    from pathlib import Path

    from PIL import Image

    from patina.tex import scan

    folder = Path(folder).resolve()
    info = scan.resolve(folder.name, folder.parent)

    def load(name, colour=False):
        a = np.asarray(Image.open(info.files[name]))
        table = np.linspace(0, 1, 256 if a.dtype == np.uint8 else 65536, dtype=np.float32)
        if colour:
            table = linear(table)
        elif name == "displacement":                          # 0 is the lowest point, 1 the highest
            table = ((table - table[a.min()]) / max(table[a.max()] - table[a.min()], 1e-6)).clip(0, 1)
        chans = [a[..., i] for i in range(3)] if colour else [a if a.ndim == 2 else a[..., 0]]
        out = [np.asarray(Image.fromarray(table[c]).resize((size, size), Image.Resampling.BOX)) for c in chans]
        return np.stack(out, -1) if colour else out[0]

    with ThreadPoolExecutor(3) as pool:
        jobs = {k: pool.submit(load, n, n == "albedo") for k, n in (("albedo", "albedo"), ("rough", "roughness"), ("height", "displacement"))}
        maps = {k: j.result() for k, j in jobs.items()}
    return {**maps, "depth": info.height_m / info.size_m[0]}, float(info.size_m[0])


def _pack(v):
    """A study as JSON: arrays keep their type."""
    if isinstance(v, dict):
        return {k: _pack(x) for k, x in v.items()}
    if isinstance(v, np.ndarray):
        return {"array": v.tolist(), "type": v.dtype.str}
    if isinstance(v, (list, tuple)):
        return [_pack(x) for x in v]
    return v.item() if isinstance(v, np.generic) else v


def _unpack(v):
    if isinstance(v, dict):
        return np.array(v["array"], v["type"]) if v.keys() == {"array", "type"} else {k: _unpack(x) for k, x in v.items()}
    return [_unpack(x) for x in v] if isinstance(v, list) else v


def scan_study(folder, size: int = SIZE) -> tuple[dict, float, dict]:
    """(maps, real width in m, study) of a scan folder. The study is kept in patina's cache folder (numbers and the masks of the parts, no
    maps), because a recipe is compared with the same scan again and again while it is worked on."""
    import hashlib
    import json
    from pathlib import Path

    from patina.mesh.build import cache_root

    maps, tile = scan_maps(folder, size)
    h = hashlib.sha256(Path(__file__).read_bytes() + repr((size, tile, maps["depth"])).encode())
    for k in ("albedo", "rough", "height"):
        h.update(np.ascontiguousarray(maps[k]).data)
    file = cache_root() / "study" / f"{h.hexdigest()[:32]}.npz"
    try:
        with np.load(file) as z:
            s = _unpack(json.loads(str(z["study"])))
            s["masks"] = list(np.unpackbits(z["masks"], axis=-1, count=size).astype(bool))
        return maps, tile, s
    except (OSError, ValueError, KeyError):                   # not there yet, or written halfway
        pass
    s = study(maps, tile)
    tmp = file.with_name(f"{file.stem}.{os.getpid()}.tmp.npz")
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(tmp, study=json.dumps(_pack({k: v for k, v in s.items() if k != "masks"})), masks=np.packbits(np.stack(s["masks"]), axis=-1))
        os.replace(tmp, file)
    except OSError:                                           # a folder that cannot be written costs time and nothing else
        tmp.unlink(missing_ok=True)
    return maps, tile, s


def recipe_maps(doc: dict, size: int = SIZE, supersample: int = 1) -> tuple[dict, float | None]:
    """(maps, stated width in m or None) of a compiled recipe."""
    from patina.core.evaluator import evaluate

    res = evaluate(doc, size=(size, size), outputs=[c for c in ("albedo", "roughness", "height") if c in doc["outputs"]], supersample=supersample)
    f, info = res.fields, res.material or {}
    ts = info.get("tile_size")
    none = np.zeros((size, size), np.float32)
    return ({"albedo": np.clip(f["albedo"][..., :3], 0, 1).astype(np.float32), "rough": np.clip(f.get("roughness", none + 0.5), 0, 1),
             "height": f.get("height", none), "depth": info.get("depth") or 0.0}, float(ts[0] if isinstance(ts, (list, tuple)) else ts) if ts else None)
