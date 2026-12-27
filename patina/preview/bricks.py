"""The bricks of a picture: ``patina measure --rows bricks`` and ``patina start bricks``.

``find`` learns from the picture itself what its mortar looks like, light or dark, and lays courses and head joints where they fit best as a whole, so a joint
that is hidden, stained or missing does not throw the rest off. ``colours`` measures what the node ``bricks`` needs to look like them: the colour of the clay
place by place, the mortar, and by how much both wander from patch to patch and from grain to grain.

Lengths here are pixels of the picture that is given, which is at most ``MOST`` wide or high.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import fft
from scipy import ndimage as nd

MOST = 1024                         # a course of 40 is still 25 pixels high
SURE = 0.35                         # a brick beside a joint that is less clear than this is a guess
CLEAR = 0.6                         # joints less clear than this have no colour of their own (painted over): only the rhythm is left
LUM = np.array([0.2126, 0.7152, 0.0722])


@dataclass
class Wall:
    boxes: np.ndarray               # left, top, right, bottom of every brick; may reach over the border where the picture repeats
    sure: np.ndarray                # how clear the joints beside it are, 1 = as usual in this picture
    course: float                   # height of a course, brick and joint
    long: float                     # how long a usual brick is, with its joint
    joint: float                    # width of the joints
    mortar: np.ndarray              # how much each pixel looks like mortar (above 0) or brick (below)


@dataclass
class Colours:
    clay: np.ndarray                # n x n linear colours of the bricks, without the joints
    bed: np.ndarray                 # m x m of the joints
    each: np.ndarray                # of each brick
    patch: tuple                    # (low, high) factors on the colour: how it wanders inside a brick
    tint: tuple                     # ... the second way it does
    grain: tuple                    # ... from grain to grain
    sand: tuple                     # ... of the mortar
    burnt: np.ndarray               # colour of the dark spots
    burnt_share: float              # of the bricks
    smeared: float                  # share of the bricks that looks like mortar
    film: np.ndarray                # n x n: where that is, 0..1
    light: float                    # painted-in light that was taken out: how much brighter one side of the bricks was than the other


# ------------------------------------------------------------------------------------------------ helpers


def linear(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def lab(rgb):
    x = linear(rgb) @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]]) / np.array([0.9505, 1, 1.089])
    f = np.where(x > 0.008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def edge(around: bool) -> str:
    return "wrap" if around else "nearest"


def smooth(v, sigma, around):
    return nd.gaussian_filter1d(v, sigma, mode=edge(around))


def chains(scores, lo: int, hi: int, lengths, stiff: float, around: bool) -> list[list[int]]:
    """For each line of scores the cuts that together score best: the score of their places, minus a cost for steps unlike the usual ones.
    lengths: [(length, extra cost)]"""
    scores = np.atleast_2d(np.asarray(scores, float))
    many, n = scores.shape
    hi = max(min(hi, n - 1), lo + 1)
    g = np.arange(lo, hi + 1)
    cost = np.min([stiff * np.log(g / long) ** 2 + c for long, c in lengths], 0)
    line = np.arange(many * 3 if around else many)

    def run(s, start):
        best, prev = start, np.full(s.shape, -1)
        for i in range(lo, s.shape[1]):
            far = min(i, hi)                                        # steps back that stay inside
            v = best[:, i - far:i - lo + 1][:, ::-1] - cost[:far - lo + 1]
            k = v.argmax(1)
            v = v[line, k] + s[:, i]
            up = v > best[:, i]
            best[up, i], prev[up, i] = v[up], i - g[k[up]]
        return best, prev

    def back(prev, i):
        out = [int(i)]
        while prev[i] >= 0:
            i = prev[i]
            out.append(int(i))
        return out[::-1]

    if not around:
        start = np.full(scores.shape, -1e9)
        start[:, :hi + 1] = scores[:, :hi + 1]                      # the first one may be cut off by the border
        best, prev = run(scores, start)
        return [back(p, n - 1 - int(np.argmax(b[::-1][:hi + 1]))) for b, p in zip(best, prev)]
    first = np.argsort(-scores, 1)[:, :3]                           # round the border: from one of the clearest places back to itself, a turn later
    s = np.stack([np.append(np.roll(v, -f), v[f]) for v, fs in zip(scores, first) for f in fs])
    start = np.full(s.shape, -1e9)
    start[:, 0] = s[:, 0]
    best, prev = run(s, start)
    out = []
    for i in range(many):
        k = 3 * i + int(np.argmax(best[3 * i:3 * i + 3, n]))
        out.append(sorted(int((q + first[i, k - 3 * i]) % n) for q in back(prev[k], n)[:-1]))
    return out


def soften(a, sigma: float, side: bool, up: bool):
    """gaussian blur of (h, w) or (h, w, c), quick for wide ones too"""
    if sigma < 5:
        return nd.gaussian_filter(a, (sigma, sigma, 0)[:a.ndim], mode=(edge(up), edge(side), "nearest")[:a.ndim])
    for ax, around in ((0, up), (1, side)):
        n, pad = a.shape[ax], 0 if around else math.ceil(3 * sigma)
        b = np.moveaxis(a, ax, 0)
        b = np.pad(b, ((pad, pad), *((0, 0),) * (a.ndim - 1)), mode="edge") if pad else b
        k = np.exp(-2 * (np.pi * sigma * np.fft.rfftfreq(len(b))) ** 2)
        b = fft.irfft(fft.rfft(b, axis=0) * k.reshape(-1, *(1,) * (a.ndim - 1)), len(b), axis=0)[pad:pad + n]
        a = np.moveaxis(b, 0, ax)
    return a


def repeats_after(v, lo: int, hi: int, around: bool) -> tuple[np.ndarray, list[int]]:
    """how alike profiles (one per line of v) are to themselves some steps on, and the steps where that peaks"""
    v = v - v.mean(1, keepdims=True)
    n = v.shape[1]
    a = np.fft.irfft((np.abs(np.fft.rfft(v, n if around else 2 * n, axis=1)) ** 2).sum(0))[:n]
    a = nd.gaussian_filter1d(a / max(a[0], 1e-12), 1)
    return a, [i for i in range(max(lo, 3), min(hi, len(a) // 2, n // 2)) if a[i] >= a[i - 1] and a[i] > a[i + 1]]


def period(v, lo: int, hi: int, around: bool) -> float:
    """the shortest clear one of them"""
    a, pk = repeats_after(v, lo, hi, around)
    if not pk:
        return (lo + hi) / 2
    if not around:
        n = v.shape[1]
        a = a / np.maximum(n - np.arange(len(a)), 1) * n
    top = max(a[i] for i in pk)
    return float(next(i for i in pk if a[i] > 0.72 * top))


def periods(v, lo: int, hi: int, around: bool) -> list[float]:
    """all that are worth a try: the clearest ones, a half and a third of them"""
    a, pk = repeats_after(v, lo, hi, around)
    out: list[float] = []
    for p in [q / k for q in sorted(pk, key=lambda i: -a[i])[:4] for k in (1, 2, 3)]:
        if p >= lo and all(abs(math.log(p / o)) > 0.07 for o in out):
            out.append(p)
    return out or [(lo + hi) / 2]


# ------------------------------------------------------------------------------------------------ courses


def profiles(look, up: bool):
    """what sets a row apart from those above and below it, at 12 places along it: a stain is only at some"""
    h = look.shape[0]
    busy = nd.uniform_filter1d(np.abs(np.diff(look[..., 0], axis=1, append=look[:, :1, 0])), 9, axis=1)
    out = []
    for f in (look[..., 0], look[..., 1], look[..., 2], busy):
        b = np.stack([np.median(part, 1) for part in np.array_split(f, 12, 1)])
        b = b - nd.gaussian_filter1d(b, h / 14, axis=1, mode=edge(up))
        out.append(b / (np.median(np.abs(b)) * 1.48 + 0.15))
    return np.concatenate(out)


def level(s, top: float):
    return (s - np.median(s)) / (np.percentile(s, top) - np.median(s) + 1e-9)


def courses(s, p: float, up: bool) -> list[int]:
    return chains(np.clip(s, -0.5, 1.3), max(4, int(p * 0.6)), int(p * 1.7) + 1, [(p, 0)], 6.0, up)[0]


def away(cuts, h: int, up: bool):
    """how far each row is from the nearest cut"""
    d = np.abs(np.arange(h)[:, None] - np.array(cuts))
    return (np.minimum(d, h - d) if up else d).min(1)


def bed_joints(prof, p: float, up: bool) -> list[tuple[list[int], float]]:
    """courses about p high: first with the joints on the rare side of the profiles, then with what looked like joints taken for the bricks"""
    h = prof.shape[1]
    s = np.clip([np.mean(np.clip(b - np.median(b), -3, 3) ** 3) for b in prof], -4, 4) @ np.clip(prof, -3, 3)
    for _ in range(4):
        s = level(smooth(s, 0.7, up), 97)
        cuts = courses(s, p, up)
        on = np.zeros(h, bool)
        on[np.array(cuts) % h] = True
        near, mid = nd.binary_dilation(on, iterations=max(1, round(p * 0.06))), ~nd.binary_dilation(on, iterations=max(2, round(p * 0.25)))
        if not mid.any():
            break
        s = (prof[:, near].mean(1) - prof[:, mid].mean(1)) / (prof[:, mid].std(1) + prof[:, near].std(1) + 0.2) @ np.clip(prof, -4, 4)
        p = float(np.median(np.diff(cuts))) if len(cuts) > 2 else p
    return [(cuts, p), (courses(-s, p, up), p)]


class Look:
    """a picture in Lab, and what is needed again and again to tell mortar from brick: the kind of colour of each pixel and how rough it is there"""

    def __init__(self, v):
        self.v = v
        self.soft = nd.gaussian_filter(v, (1, 1, 0))
        rough = np.log(0.3 + nd.gaussian_filter(np.abs(v[..., 0] - self.soft[..., 0]), 2))
        q = self.soft / (4, 2.5, 2.5)
        q = np.round(q - q.reshape(-1, 3).min(0)).astype(int)
        self.shape = tuple(q.reshape(-1, 3).max(0) + 1)
        self.kind = np.ravel_multi_index(tuple(np.moveaxis(q, -1, 0)), self.shape)
        self.rough = np.clip(((rough - rough.min()) / (np.ptp(rough) + 1e-6) * 23).astype(int), 0, 22)

    def like(self, near, far):
        """how much each pixel looks like those of near rather than like those of far: the log of the ratio"""
        def share(of, n, shape, sigma):
            c = nd.gaussian_filter(np.bincount(of, minlength=n).astype(float).reshape(shape), sigma)
            return (c / max(c.sum(), 1e-9)).ravel()

        a, b = (share(self.kind[m], math.prod(self.shape), self.shape, 1.1) for m in (near, far))
        c, d = (share(self.rough[m], 23, (23,), 1.5) for m in (near, far))
        return np.clip(np.log((a + 2e-5) / (b + 2e-5))[self.kind] + 0.5 * np.log((c + 0.005) / (d + 0.005))[self.rough], -4, 4)


def apart(look: Look, cuts, p: float, up: bool) -> float:
    """how well the joints of these courses differ from the bricks, in the half of the picture they were not learnt from"""
    h, w, _ = look.v.shape
    d = away(cuts, h, up)
    on, off = d <= max(1, p * 0.05), d > p * 0.2
    if not off.any():
        return -9.0
    wide = lambda v: np.repeat(v[:, None], w, 1)
    left = np.repeat((np.arange(w) * 8 // w % 2 == 0)[None], h, 0)
    out = 0.0
    for a in (left, ~left):
        rows = np.where(a, 0, look.like(wide(on) & a, wide(off) & a)).sum(1) / (~a)[0].sum()
        out += float(np.percentile(rows[on], 25) - np.percentile(rows[off], 88))      # every one of the joints, not most of them
    v = look.soft
    spread = lambda rows: np.mean([np.std(v[rows][..., k]) + np.mean(np.abs(v[rows][..., k] - np.median(v[rows][..., k]))) for k in range(3)]) + 0.05
    return out / 2 + 2 * math.log(spread(off) / spread(on))         # mortar is one stuff, bricks are many


def find_courses(look, up: bool) -> tuple[float, list[int], float]:
    """how clear, where, how high"""
    h, w, _ = look.shape
    small = look if w <= 512 else nd.uniform_filter(look, (1, round(w / 512), 0))[:, ::round(w / 512)]
    lo, hi = max(6, h // 90), h // 3
    prof = profiles(small, up)
    small = Look(small)
    tries = [(apart(small, c, q, up), c, q) for p in periods(prof, lo, hi, up) for c, q in bed_joints(prof, p, up) if len(c) > 1]
    if not tries:
        return 0.0, [], 0.0
    first = tries[0]
    for _, c, q in sorted(tries, key=lambda t: -t[0])[:2]:          # with the look of the mortar the best of them found: how high are the courses?
        for _ in range(2):
            d = away(c, h, up)
            wide = lambda v: np.repeat(v[:, None], small.v.shape[1], 1)
            m = small.like(wide(d <= max(1, q * 0.05)), wide(d > q * 0.2))
            s = smooth(level(m.mean(1), 95), 0.7, up)
            again = [(courses(s, p, up), p) for p in periods(np.stack([b.mean(1) for b in np.array_split(m, 8, 1)]), lo, hi, up)]
            again = [(apart(small, k, p, up), k, p) for k, p in again if len(k) > 1]
            if not again:
                break
            tries.append(max(again, key=lambda t: t[0]))
            _, c, q = tries[-1]
    best = max(tries, key=lambda t: t[0])
    return best if best[0] >= CLEAR else (best[0], *first[1:])


# ------------------------------------------------------------------------------------------------ bricks


def find(rgb: np.ndarray, side: bool = True, up: bool = True) -> Wall | None:
    """The bricks of a picture (h, w, 3), 0 to 1 as stored. side, up: it goes on over its left and right, its upper and lower border."""
    look = lab(rgb)
    h, w, _ = look.shape
    clear, cuts, p = find_courses(look, up)
    if not cuts:
        return None
    look, m = Look(look), None
    for _ in range(3):
        d = away(cuts, h, up)
        near, far = (np.repeat(v[:, None], w, 1) for v in (d <= max(1, p * 0.05), d > p * 0.27))
        if m is not None:
            far = far & (m < 0.5)                                   # head joints are no brick
        m = look.like(near, far)
        s = level(m.mean(1), 97)
        new = courses(smooth(s, 0.7, up), p, up)
        if len(new) < 2:
            break
        cuts, p = new, float(np.median(np.diff(new)))
    mid = int(p / 2)
    prof = np.median([s[(k + np.arange(-mid, mid + 1)) % h] for k in cuts], 0)
    half = max(1.0, 0.5 * np.sum(prof > 0.5 * prof[max(mid - 2, 0):mid + 3].max()))      # half the width of the joints
    if up:
        ends = [*cuts, cuts[0] + h]
    else:                                                           # the courses the border cuts off
        ends = ([-half] if cuts[0] > 0.3 * p else []) + cuts + ([h + half] if h - cuts[-1] > 0.3 * p else [])
    rows = list(zip(ends, ends[1:]))
    lines = []
    for a, b in rows:
        ys = np.arange(int(a + half + 1), max(int(b - half), int(a + half) + 2)) % h
        v = np.clip(m[ys], -2, 2)
        v = v.mean(0) + 0.5 * np.percentile(v, 25, 0)               # from top to bottom, not a blot
        lines.append(smooth(v, max(0.8, half * 0.45), side) - smooth(v, p * 0.8, side))
    lines = np.array(lines)
    lines /= np.median(np.percentile(lines, 96, axis=1)) + 1e-9
    long = period(np.clip(lines, 0, 1.5), int(p * 1.1), int(p * 6.5), side)
    # all of one length, or a long and a short one in turn, which repeat as a pair: which finds more joints that are there?
    kinds = [[(long, 0), (long / 2, 0.35), (long * 0.75, 0.6)], [(long * 0.65, 0), (long * 0.35, 0.05), (long / 2, 0.35), (long, 0.6)],
             [(long / 2, 0), (long / 4, 0.35), (long * 0.375, 0.6)], [(long * 2, 0), (long, 0.35), (long * 1.5, 0.6)]]

    def lay(kind, vs):
        """for each course the cuts and how good they are"""
        low, top = min(x for x, _ in kind), max(x for x, _ in kind)
        s = np.clip(vs, -0.6, 1.4) - 0.15
        out = []
        for v, q in zip(s, chains(s, max(3, int(low * 0.65)), int(top * 1.6) + 1, kind, 9.0, side)):
            steps = np.diff(q + ([q[0] + w] if side else []))
            out.append((sum(v[k % w] for k in q) - sum(min(9 * math.log(x / y) ** 2 + c for y, c in kind) for x in steps), q))
        return out

    if clear < CLEAR:
        kinds = [[(long, 0)]]
    laid = [lay(k, lines) for k in kinds]
    usual = max(laid, key=lambda k: sum(good for good, _ in k))
    unseen = lambda v, q: np.mean([v[k % w] < SURE for k in q])
    cut = [q if unseen(v, q) <= 0.3 else max((k[i] for k in laid), key=lambda t: t[0])[1] for i, (v, (_, q)) in enumerate(zip(lines, usual))]      # courses of long ones and courses of short ones: each its own
    seen = [i for i, (v, q) in enumerate(zip(lines, cut)) if unseen(v, q) <= 0.3]
    for i, (v, q) in enumerate(zip(lines, cut)):
        like = [k for k in seen if (k - i) % 2 == 0]
        if like and unseen(v, q) > 0.6:                             # hardly a joint to be seen: every second course has them at the same places
            cut[i] = cut[min(like, key=lambda k: abs(k - i))]
    boxes = []
    for (a, b), v, q in zip(rows, lines, cut):
        at = lambda k: 1.0 if not 0 <= k < w and not side else v[int(k) % w]
        if side:
            q = [*q, q[0] + w]
        else:
            q = ([-half] if q[0] > 2 * half + 2 else []) + q + ([w + half] if w - q[-1] > 2 * half + 2 else [])
        boxes += [(x0, a, x1, b, min(at(x0), at(x1))) for x0, x1 in zip(q, q[1:])]
    # every brick has its own borders: where the look changes from mortar to brick
    r = max(2, int(half * 1.8))
    out = []
    for x0, y0, x1, y1, how in boxes:
        ix, iy = np.arange(int(x0 + r + 1), int(x1 - r)), np.arange(int(y0 + half + 1), int(y1 - half))
        if len(ix) < 2 or len(iy) < 2:
            continue
        pick = lambda ys, xs: m[np.ix_(np.asarray(ys) % h if up else np.clip(ys, 0, h - 1), np.asarray(xs) % w if side else np.clip(xs, 0, w - 1))]

        def border(c, sign, upright):
            if not upright and not up and not 0 <= c < h or upright and not side and not 0 <= c < w:
                return c + sign * half                              # cut off by the picture
            t = (c + sign * np.arange(r + 1)).astype(int)
            v = nd.gaussian_filter1d(pick(iy, t).mean(0) if upright else pick(t, ix).mean(1), 0.6)
            k = np.nonzero(v < (v[:2].max() + v[-2:].min()) / 2)[0]
            return c + sign * (k[0] if len(k) else half)

        out.append((border(x0, 1, True), border(y0, 1, False), border(x1, -1, True), border(y1, -1, False), how))
    if not out:
        return None
    out = np.array(out, float)
    lens = out[:, 2] - out[:, 0] + 2 * half
    return Wall(out[:, :4], out[:, 4], p, float(np.median(lens)), 2 * half, m)


# ------------------------------------------------------------------------------------------------ colours


def places(wall: Wall, h: int, w: int, side: bool, up: bool):
    """for every pixel: the number of its brick from 1 (0 = joint), and where on it, 0..1 across and down"""
    own, u, v = np.zeros((h, w), int), np.zeros((h, w)), np.zeros((h, w))
    for i, (x0, y0, x1, y1) in enumerate(wall.boxes, 1):
        ys, xs = np.arange(math.ceil(y0), math.floor(y1) + 1), np.arange(math.ceil(x0), math.floor(x1) + 1)
        ys, xs = ys if up else ys[(ys >= 0) & (ys < h)], xs if side else xs[(xs >= 0) & (xs < w)]
        if not len(ys) or not len(xs):
            continue
        at = np.ix_(ys % h, xs % w)
        own[at] = i
        u[at] = ((xs - x0) / max(x1 - x0, 1))[None]
        v[at] = ((ys - y0) / max(y1 - y0, 1))[:, None]
    return own, u, v


def without_light(lin, own, u, v, ok) -> tuple[np.ndarray, float]:
    """Light that was painted or photographed into the bricks, taken out. Clay is as dark at one side of a brick as at the other when you look at all bricks
    together; light is not. So only what differs between top and bottom, left and right, on the average of all of them, is taken for light."""
    y = np.log(np.maximum(lin @ LUM, 1e-3))
    on = (own > 0) & ok
    if on.sum() < 500:
        return lin, 0.0
    mid = nd.median(np.where(on, y, 0), np.where(on, own, 0), np.arange(own.max() + 1))
    off = np.clip(y - mid[own], -1, 1)
    out, most = np.zeros_like(y), 0.0
    for t in (u, v):
        k = np.minimum((t * 16).astype(int), 15)
        n = np.bincount(k[on], minlength=16)
        s = np.array([np.median(off[on & (k == i)]) if n[i] > 20 else 0.0 for i in range(16)])
        s = nd.gaussian_filter1d((s - s[::-1]) / 2, 0.7)
        most = max(most, float(np.ptp(s)))
        out += np.interp(t * 16 - 0.5, np.arange(16), s)
    return lin / np.exp(np.where(own > 0, out, 0))[..., None], most


def blots(dark, course: float):
    """of the dark places the compact ones: molten iron makes blots, while cracks and folds are long and smoke is wide"""
    lab_, n = nd.label(dark)
    if not n:
        return dark
    size = np.bincount(lab_.ravel(), minlength=n + 1)
    keep = np.zeros(n + 1, bool)
    for i, at in enumerate(nd.find_objects(lab_), 1):
        a, b = sorted(s.stop - s.start for s in at)
        keep[i] = size[i] >= 6 and b < 0.35 * course and b < 2.2 * a and size[i] > 0.42 * a * b
    return keep[lab_]


def colours(rgb: np.ndarray, wall: Wall, side: bool = True, up: bool = True, ok: np.ndarray | None = None, cells: int = 96, bed_cells: int = 24) -> Colours:
    """ok: the pixels that count."""
    h, w, _ = rgb.shape
    ok = np.ones((h, w), bool) if ok is None else ok
    lin = np.maximum(linear(rgb), 3e-4)
    own, u, v = places(wall, h, w, side, up)
    lin, light = without_light(lin, own, u, v, ok)
    on = (own > 0) & ok & (rgb.min(-1) < 0.985)                     # glints: burnt-out white says nothing about clay, while mortar may well be white
    joint = ~nd.binary_dilation(own > 0, iterations=2 if wall.joint > 6 else 1 if wall.joint > 3 else 0) & (wall.mortar > 0) & ok
    if joint.sum() < 50:
        joint = (own == 0) & ok
    if joint.sum() < 50:
        joint = ok & (wall.mortar >= np.percentile(wall.mortar, 95))

    def mean(k, sigma):
        rest = lin[k].mean(0) if k.any() else lin.mean((0, 1))
        v = soften(np.dstack([lin * k[..., None], k]), sigma, side, up).clip(0)
        return (v[..., :3] + 1e-6 * rest) / (v[..., 3:] + 1e-6)

    def grid(a, n):
        return a[np.ix_(((np.arange(n) + 0.5) * h / n).astype(int), ((np.arange(n) + 0.5) * w / n).astype(int))]

    # shadows of the bricks on the mortar, and glints: what is far from the mortar around it does not count
    lum = lin @ LUM
    usual = mean(joint, wall.course * 0.6) @ LUM
    lit = joint & (lum > 0.55 * usual) & (lum < 2.2 * usual)
    joint = lit if lit.sum() > 0.4 * joint.sum() else joint
    inner = nd.binary_erosion(own > 0, iterations=2) & on
    inner = inner if inner.sum() > 200 else on

    def ways(k, fine, wide, n):
        """the ways the colour wanders most, as factors on what is around: (low, high) of each"""
        r = np.log(np.maximum((mean(k, fine) if fine else lin), 1e-5) / np.maximum(mean(k, wide), 1e-5))[k]
        if len(r) < 20:
            return [(np.ones(3), np.ones(3))] * n
        r = np.clip(r - np.median(r, 0), -1.2, 0.8)
        _, vec = np.linalg.eigh(np.cov(r.T))
        out = []
        for i in range(n):
            d = vec[:, 2 - i]
            d = d * (np.sign(d.sum() if i == 0 else d[0]) or 1)
            out.append(tuple(np.exp(d * q) for q in np.percentile(r @ d, (8, 92))))
        return out

    (patch, tint), (grain,), (sand,) = ways(inner, 1.3, wall.course * 0.21, 2), ways(inner, 0, 2.0, 1), ways(joint, 0, 2.0, 1)
    dark = inner & (lum < 0.42 * (mean(inner, wall.course * 0.26) @ LUM))
    dark = blots(dark, wall.course)
    burnt = np.percentile(lin[dark], 20, axis=0) if dark.sum() > 10 else 0.15 * lin[on].mean(0) if on.any() else np.full(3, 0.01)
    each = np.stack([nd.median(lin[..., c], np.where(on, own, 0), np.arange(1, len(wall.boxes) + 1)) for c in range(3)], -1)
    each = np.where(np.isfinite(each) & (each > 0), each, lin[on].mean(0) if on.any() else 0.2)
    left = on & (nd.gaussian_filter(wall.mortar, 1) > 0.7)          # mortar on a brick is not its colour: measured apart, so that it can get borders of its own
    near = soften(np.dstack([left, on]).astype(float), wall.course * 0.06, side, up).clip(0)
    clay = mean(on & ~left, wall.course * 0.085)
    bare = soften((on & ~left).astype(float), wall.course * 0.085, side, up)
    clay = np.where((bare < 0.02)[..., None], np.maximum(mean(on & ~left, wall.course * 0.5), 1e-4), clay)      # all covered: as beside it
    return Colours(grid(clay, cells), grid(mean(joint, wall.course * 0.9), bed_cells), each, patch, tint, grain, sand, burnt,
                   float(dark.sum() / max(inner.sum(), 1)), float((wall.mortar[inner] > 0.7).mean()), grid((near[..., 0] + 1e-6) / (near[..., 1] + 1e-4), cells).clip(0, 1), light)
