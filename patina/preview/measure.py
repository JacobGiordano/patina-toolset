"""patina measure: read an original picture (a small game texture, a photo) and write what stands where as recipe values.

A model that remakes a picture otherwise guesses these numbers or writes its own script for them. The result is a ``.pat`` file that the recipe
takes over with one line, ``use("original.measured.pat")``: coarse tables (``by_place``) of colour, brightness, fine contrast and the share of
each main colour, and on request the outlines of the pieces, round spots and lines as ``layout`` parts, in pixels of the original.

It holds places and large areas only. A cell is never smaller than MIN_CELL pixels of the original: the detail is made anew, not copied.

Everything is found on a copy of S x S pixels (S = 256), whatever the size of the original; only bricks (patina/preview/bricks.py) on a larger one.
"""

from __future__ import annotations

import heapq
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from patina.preview.analyze import hex_of, load_rgb, material_colors

S = 256
MIN_CELL, MAX_CELLS, MAX_MARK = 4, 48, 96
MAX_POINTS = 28                     # corners of one outline
WHERE_Y, WHERE_X = ("top", "middle", "bottom"), ("left", "middle", "right")


# ------------------------------------------------------------------------------------------------ small tools


def linear(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def stored(v):
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055)


def pad_mode(wrap: str, axis: int) -> str:
    return "wrap" if wrap == "both" or wrap == ("y", "x")[axis] else "edge"


def blur(a: np.ndarray, sigma: float, wrap: str = "both") -> np.ndarray:
    r = max(1, int(math.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    for ax in (0, 1):
        p = np.pad(a, [(r, r) if i == ax else (0, 0) for i in range(a.ndim)], mode=pad_mode(wrap, ax))
        a = sum(w * np.take(p, np.arange(i, i + a.shape[ax]), axis=ax) for i, w in enumerate(k))
    return a


def around(rgb: np.ndarray, ok: np.ndarray, sigma: float, wrap: str) -> np.ndarray:
    """the colour of what is near and counts, for the pixels that do not; in the middle of a large hole from further away"""
    g = ok.astype(float)
    out = np.broadcast_to(rgb[ok].mean(0), rgb.shape).copy()
    for s in (16 * sigma, 4 * sigma, sigma):                        # from far to near: the nearest that has something counts
        if s > rgb.shape[0] / 3:
            continue
        w = blur(g, s, wrap)
        near = np.stack([blur(rgb[..., k] * g, s, wrap) for k in range(3)], -1) / np.maximum(w, 1e-6)[..., None]
        t = np.clip(w / 0.1, 0, 1)[..., None]
        out = out * (1 - t) + near * t
    return out


def extreme(a: np.ndarray, r: int, f, wrap: str) -> np.ndarray:
    """the largest (np.maximum) or smallest value within r pixels, in an eight-sided neighbourhood"""
    if r < 1:
        return a
    p = np.pad(a, r, mode="edge") if wrap == "none" else np.pad(np.pad(a, ((r, r), (0, 0)), mode=pad_mode(wrap, 0)), ((0, 0), (r, r)), mode=pad_mode(wrap, 1))
    h, w = a.shape
    out = a
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r + 1:
                out = f(out, p[r + dy:r + dy + h, r + dx:r + dx + w])
    return out


def otsu(v: np.ndarray) -> float:
    h, e = np.histogram(v, 128)
    c = (e[:-1] + e[1:]) / 2
    n0, n1 = np.cumsum(h), h.sum() - np.cumsum(h)
    s = np.cumsum(h * c)
    m0, m1 = s / np.maximum(n0, 1), (s[-1] - s) / np.maximum(n1, 1)
    return float(c[int(np.argmax(n0 * n1 * (m0 - m1) ** 2))])


def simplify(p: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker on an open line"""
    if len(p) < 3:
        return p
    a, b = p[0], p[-1]
    d = b - a
    n = math.hypot(*d)
    q = p[1:-1] - a
    dist = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / n if n > 1e-9 else np.hypot(q[:, 0], q[:, 1])
    i = int(np.argmax(dist)) + 1
    if dist[i - 1] <= tol:
        return np.array([a, b])
    return np.concatenate([simplify(p[:i + 1], tol)[:-1], simplify(p[i:], tol)])


def outline(mask: np.ndarray, smooth: float, tol: float) -> np.ndarray | None:
    """Corners of the largest outline of a mask (one piece, not touching the border of the array), in pixels of the mask"""
    up = 4
    m = np.pad(mask.astype(np.float32), 4)
    a = blur(np.kron(m, np.ones((up, up), np.float32)), smooth * up, "none") > 0.5
    if not a.any():
        return None
    # the border as steps between pixels, the piece on the right of each; followed round, the longest ring counts
    step = {}
    for (dy, dx), a0, a1 in (((-1, 0), (0, 0), (0, 1)), ((0, 1), (0, 1), (1, 1)), ((1, 0), (1, 1), (1, 0)), ((0, -1), (1, 0), (0, 0))):
        ys, xs = np.nonzero(a & ~np.roll(a, (-dy, -dx), (0, 1)))
        for y, x in zip(ys.tolist(), xs.tolist()):
            step.setdefault((y + a0[0], x + a0[1]), []).append((y + a1[0], x + a1[1]))
    best = []
    while step:
        at = first = next(iter(step))
        ring = [at]
        while at in step:
            to = step[at].pop()
            if not step[at]:
                del step[at]
            at = to
            if at == first:
                break
            ring.append(at)
        best = max(best, ring, key=len)
    p = np.array(best, np.float64)[:, ::-1] / up - 4
    if len(p) < 8:
        return None
    far = int(np.argmax(((p - p[0]) ** 2).sum(1)))
    while True:
        q = np.concatenate([simplify(p[:far + 1], tol)[:-1], simplify(np.concatenate([p[far:], p[:1]]), tol)[:-1]])
        if len(q) <= MAX_POINTS:
            return q
        tol *= 1.25


# ------------------------------------------------------------------------------------------------ tables


def table(v: np.ndarray, how="mean") -> np.ndarray:
    """(S, S, ...) of one cell block -> cells; v is already cut into (ny, sy, nx, sx, ...)"""
    return np.median(v, axis=(1, 3)) if how == "median" else v.mean(axis=(1, 3))


def cut(a: np.ndarray, n: int) -> np.ndarray:
    """an S x S picture as n x n cells: (n, s, n, s, ...); S is brought to a multiple of n first"""
    s = max(int(round(a.shape[0] / n)), 2)
    idx = ((np.arange(n * s) + 0.5) / (n * s) * a.shape[0]).astype(int)
    a = a[idx][:, idx]
    return a.reshape(n, s, n, s, *a.shape[2:])


def fill(t: np.ndarray, have: np.ndarray, wrap: str = "both") -> np.ndarray:
    """cells without a reading take the mean of their neighbours, from the known ones outwards"""
    t, have = t.copy(), have.copy()
    if not have.any():
        return t
    while not have.all():
        w = sum(shift(have.astype(float), s, ax, wrap) for ax in (0, 1) for s in (1, -1))
        v = sum(shift(np.where(have[..., None], t, 0.0), s, ax, wrap) for ax in (0, 1) for s in (1, -1))
        new = ~have & (w > 0)
        t[new] = v[new] / w[new][:, None]
        have |= new
    return t


def shift(a: np.ndarray, s: int, ax: int, wrap: str) -> np.ndarray:
    """np.roll that does not go round where the picture does not"""
    a = np.roll(a, s, ax)
    if wrap not in ("yx"[ax], "both"):
        a[(slice(None),) * ax + (0 if s > 0 else -1,)] = 0
    return a


def by_part(rgb_lin: np.ndarray, mask: np.ndarray, n: int, at_least: float = 0.12, wrap: str = "both") -> np.ndarray:
    """linear colour of the pixels of the mask, cell by cell; empty cells filled in"""
    m = cut(mask.astype(np.float64), n)
    c = cut(rgb_lin, n)
    share = m.mean((1, 3))
    t = (c * m[..., None]).sum((1, 3)) / np.maximum(m.sum((1, 3)), 1e-9)[..., None]
    return fill(t, share >= min(at_least, max(share.max(), 1e-6)), wrap)


def hex_rows(t: np.ndarray, colour: bool) -> str:
    a = np.clip(np.round(t * 255), 0, 255).astype(int)
    if colour:
        return "\n".join("#" + "".join("%02x%02x%02x" % tuple(c) for c in r) for r in a)
    return "\n".join("x" + "".join("%02x" % v for v in r) for r in a)


# ------------------------------------------------------------------------------------------------ pieces and their joints


def joint_score(lum: np.ndarray, rgb: np.ndarray, joints: str, width: float, wrap: str) -> tuple[np.ndarray, float]:
    """how much each pixel looks like a joint, and from where on it is one. joints: light, dark or #rrggbb (one or more, comma)"""
    if joints.startswith("#"):
        want = np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in joints.split(",")])
        d = np.sqrt(((rgb[:, :, None] - want) ** 2).sum(-1)).min(-1)
        j = blur(-d, 0.6, wrap)
    else:
        v = blur(lum if joints == "light" else -lum, 0.6, wrap)
        r = max(int(round(width / 2)) + 1, 2)
        base = extreme(extreme(v, r, np.minimum, wrap), r, np.maximum, wrap)          # what is left without thin bright lines
        j = v - blur(base, r, wrap)
    return j, otsu(j)


def without_specks(m: np.ndarray, least: float, wrap: str) -> np.ndarray:
    """the mask without its pieces smaller than ``least`` pixels"""
    from patina.preview.study import label
    if wrap != "both":
        m = m.copy()
        n = m.shape[0]
        big = np.zeros((2 * n, 2 * n), bool)                        # label() goes round; an empty border stops it
        big[:n, :n] = m
        lab = label(big)[:n, :n]
    else:
        lab = label(m)
    size = np.bincount(lab.ravel(), minlength=lab.max() + 1)
    size[0] = 0
    return size[lab] >= least


def neighbours(y, x, n, wrap):
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        ny, nx = y + dy, x + dx
        if not 0 <= ny < n:
            if wrap not in ("y", "both"):
                continue
            ny %= n
        if not 0 <= nx < n:
            if wrap not in ("x", "both"):
                continue
            nx %= n
        yield ny, nx


def basins(d: np.ndarray, wrap: str, keep: float) -> np.ndarray:
    """Split a mask at its waists: labels grown from the deepest places down; two of them become one where the waist between them is
    nearly as wide (over ``keep`` of the narrower one)."""
    n = d.shape[0]
    lab = np.zeros((n, n), np.int32)
    order = np.argsort(-d, axis=None)
    parent, peak = [0], [0.0]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    flat = d.ravel()
    for o in order:
        v = float(flat[o])
        if v <= 0:
            break
        y, x = divmod(int(o), n)
        near = sorted({root(lab[p]) for p in neighbours(y, x, n, wrap) if lab[p]}, key=lambda i: -peak[i])
        if not near:
            parent.append(len(parent))
            peak.append(v)
            lab[y, x] = len(parent) - 1
            continue
        lab[y, x] = near[0]
        for other in near[1:]:
            if v > keep * peak[other] or peak[other] - v < 1.2:
                parent[other] = near[0]
    return np.array([root(i) for i in range(len(parent))])[lab]


def grow(j: np.ndarray, seeds: list[tuple[float, float]], wrap: str) -> np.ndarray:
    """every pixel goes to the seed it reaches with the least joint in the way"""
    n = j.shape[0]
    lab, cost = np.zeros((n, n), np.int32), np.full((n, n), np.inf)
    lo, hi = np.percentile(j, 20), np.percentile(j, 98)
    step = 0.02 + np.clip((j - lo) / max(hi - lo, 1e-6), 0, 1) ** 2
    heap = []
    for i, (x, y) in enumerate(seeds, 1):
        y0, x0 = min(max(int(y), 0), n - 1), min(max(int(x), 0), n - 1)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                p = ((y0 + dy) % n, (x0 + dx) % n)
                cost[p] = 0
                heapq.heappush(heap, (0.0, i, p))
    while heap:
        c, i, (y, x) = heapq.heappop(heap)
        if lab[y, x]:
            continue
        lab[y, x] = i
        for p in neighbours(y, x, n, wrap):
            if not lab[p]:
                k = c + step[p] * (1.4 if p[0] != y and p[1] != x else 1.0)
                if k < cost[p]:
                    cost[p] = k
                    heapq.heappush(heap, (k, i, p))
    return lab


@dataclass
class Piece:
    pts: np.ndarray                 # corners in pixels of the S x S copy, may reach over the border where the picture wraps
    guess: bool = False


def outlines(lab: np.ndarray, wrap: str, smallest: float) -> list[Piece]:
    n, out = lab.shape[0], []
    for i in np.unique(lab[lab > 0]):
        m = lab == i
        if m.sum() < smallest:
            continue
        sh = [0, 0]
        for ax, name in ((0, "y"), (1, "x")):                       # a piece over the border: roll it into the middle
            on = m.any(1 - ax)
            if wrap in (name, "both") and on[0] and on[-1] and not on.all():
                gap = int(np.argmin(on))
                sh[ax] = -gap
                m = np.roll(m, -gap, ax)
        ys, xs = np.nonzero(m)
        y0, x0 = max(ys.min() - 3, 0), max(xs.min() - 3, 0)
        m = np.pad(m[y0:ys.max() + 4, x0:xs.max() + 4], 3)
        r = min(2, int(math.sqrt(m.sum()) / 9))                     # thin tongues along the joints are no part of the piece
        body = extreme(extreme(m.astype(np.uint8), r, np.minimum, "none"), r, np.maximum, "none") > 0
        p = outline(body if body.sum() > 0.5 * m.sum() else m, 0.9, 0.55)
        if p is None:
            continue
        p = p + np.array([x0 - 3 - sh[1], y0 - 3 - sh[0]], np.float64)
        c = p.mean(0)
        p = p - np.array([n * math.floor(c[0] / n) if sh[1] else 0, n * math.floor(c[1] / n) if sh[0] else 0])
        out.append(Piece(p))
    out.sort(key=lambda q: (round(q.pts[:, 1].mean() / (n / 12)), q.pts[:, 0].mean()))
    return out


def joined(v: np.ndarray, wrap: str, weak: float = 0.3, least: int = 60) -> np.ndarray:
    """The pieces of a picture, v: high on the joints; labels, 0 = joint. Cut into many small basins first; then, the weakest border first, two of them
    become one as long as the border between them hardly stands out of their insides. So speckles and cracks inside a stone do not count as joints, a
    joint with a gap still does, and each piece has its own threshold: pale stones beside dark ones."""
    n = v.shape[0]
    soft, fine = blur(v, 1.6, wrap), blur(v, 0.7, wrap)
    t = otsu(soft)
    if not (soft > t).any() or (soft > t).all():
        return np.ones((n, n), np.int32)
    contrast = max(float(np.median(soft[soft > t]) - np.median(soft[soft <= t])), 1e-6)
    names, lab = np.unique(basins((soft.max() - soft) / contrast * 10 + 1e-3, wrap, 1e9), return_inverse=True)
    lab, k = lab.reshape(n, n), len(names)
    near: list[dict] = [{} for _ in range(k)]                       # for each basin: neighbour -> how high the picture is along their border
    for ax in (0, 1):
        other, high = np.roll(lab, -1, ax), np.maximum(fine, np.roll(fine, -1, ax))
        m = lab != other
        if wrap not in ("yx"[ax], "both"):
            m[(-1, slice(None)) if ax == 0 else (slice(None), -1)] = False
        key, z = np.minimum(lab, other)[m] * k + np.maximum(lab, other)[m], high[m]
        order = np.argsort(key, kind="stable")
        key, z = key[order], z[order]
        for part, at in zip(np.split(z, np.flatnonzero(np.diff(key)) + 1), key[np.r_[True, np.diff(key) > 0]] if len(key) else ()):
            x, y = divmod(int(at), k)
            near[x][y] = near[y][x] = np.concatenate([near[x][y], part]) if y in near[x] else part
    order = np.argsort(lab, axis=None, kind="stable")
    pix = np.split(fine.ravel()[order], np.cumsum(np.bincount(lab.ravel(), minlength=k))[:-1])
    inside = [float(np.percentile(p, 40)) for p in pix]
    parent, stamp = list(range(k)), [0] * k

    def cost(x, y):
        h = near[x][y]
        b = (float(np.partition(h, int(0.3 * (len(h) - 1)))[int(0.3 * (len(h) - 1))]) - max(inside[x], inside[y])) / contrast
        b += -0.5 if min(len(pix[x]), len(pix[y])) < least else 0.6 * abs(inside[x] - inside[y]) / contrast
        return b - 0.15 * max(0.0, 1 - len(h) / 6)

    heap = [(cost(x, y), x, y, 0, 0) for x in range(k) for y in near[x] if x < y]
    heapq.heapify(heap)
    while heap:
        b, x, y, sx, sy = heapq.heappop(heap)
        if parent[x] != x or parent[y] != y or stamp[x] != sx or stamp[y] != sy:
            continue
        if b > weak:
            break
        for z, h in near[y].items():
            if z != x:
                near[x][z] = near[z][x] = np.concatenate([near[x][z], h]) if z in near[x] else h
            near[z].pop(y, None)
        near[y], parent[y] = {}, x
        pix[x] = np.concatenate([pix[x], pix[y]])
        inside[x] = float(np.percentile(pix[x], 40))
        stamp[x] += 1
        for z in near[x]:
            p, q = min(x, z), max(x, z)
            heapq.heappush(heap, (cost(p, q), p, q, stamp[p], stamp[q]))
    root = np.arange(k)
    for i in range(k):
        while parent[root[i]] != root[i]:
            root[i] = parent[root[i]]
    level = np.full(k, np.inf)                                      # half way between a piece and what is round it
    for r in np.unique(root):
        rim = float(np.median(np.concatenate(list(near[r].values())))) if near[r] else np.inf
        level[r] = inside[r] + 0.5 * max(rim - inside[r], 0.25 * contrast)
    big = root[lab]
    solid = (blur(v, 1.0, wrap) < level[big]).astype(np.uint8)
    solid = extreme(extreme(solid, 1, np.maximum, wrap), 1, np.minimum, wrap)
    solid = extreme(extreme(solid, 1, np.minimum, wrap), 1, np.maximum, wrap) > 0
    for ax in (0, 1):
        solid &= big == np.roll(big, 1, ax)
    from patina.preview.study import label
    part = label(solid)                                             # of each piece only its largest part
    size = np.bincount(part.ravel())
    size[0] = 0
    owner = np.zeros(len(size), int)
    owner[part.ravel()] = big.ravel()
    best = np.zeros(k, int)
    for i in np.argsort(size, kind="stable"):
        if size[i] >= least:
            best[owner[i]] = i
    out = np.where((part > 0) & (best[big] == part), big + 1, 0)
    hole = label(out == 0)                                          # light spots within a piece belong to it
    size = np.bincount(hole.ravel())
    size[0] = 0
    out = np.where((hole > 0) & (hole != size.argmax()) & (size[hole] < 0.02 * n * n) & (best[big] > 0), big + 1, out)
    return out.astype(np.int32)


def find_pieces(lum, rgb, joints, width, wrap, seeds) -> list[Piece]:
    if not seeds:
        return outlines(joined(lum if joints == "light" else -lum if joints == "dark" else joint_score(lum, rgb, joints, width, wrap)[0], wrap), wrap, 40)
    j, t = joint_score(lum, rgb, joints, width, wrap)
    joint = j > t
    if not joints.startswith("#") and joint.any() and not joint.all():
        v = blur(lum if joints == "light" else -lum, 0.6, wrap)     # where joints meet or run along the border they are wider than one joint
        a, b = np.median(v[~joint]), np.median(v[joint])
        joint |= v > a + 0.75 * (b - a)
    solid = ~without_specks(joint, max(12.0, 1.5 * width), wrap)
    lab = grow(j, seeds, wrap)
    borders = np.zeros_like(lab, bool)
    for ax in (0, 1):
        borders |= lab != np.roll(lab, 1, ax)
    lab = np.where(~solid | borders, 0, lab)
    return outlines(lab, wrap, 40)


def peaks(v: np.ndarray, least: float, apart: int, around: bool) -> list[int]:
    out = []
    for i in np.argsort(-v):
        if v[i] < least:
            break
        if all(min(abs(i - k), len(v) - abs(i - k) if around else len(v)) >= apart for k in out):
            out.append(int(i))
    return sorted(out)


def regular(cuts: list[int], lo: float, hi: float, around: bool, usual: float | None = None) -> list[tuple[float, bool]]:
    """(place, guessed) between lo and hi, with the missing ones put in where a gap is far wider than usual"""
    if not cuts:
        return []
    ring = cuts + [cuts[0] + hi - lo] if around else [lo] + [c for c in cuts if lo + 3 < c < hi - 3] + [hi]
    gaps = np.diff(ring)
    usual = usual or float(np.median(gaps))
    out = []
    for a, g in zip(ring, gaps):
        k = max(int(round(g / usual)), 1) if g > 1.6 * usual else 1
        out += [(a + g * i / k, i > 0) for i in range(k)]
    return out + ([] if around else [(float(hi), False)])


def half_width(v: np.ndarray, at: list[int], most: float) -> float:
    """half the width of the joints in a profile that was not blurred, at half their height"""
    if not at:
        return 0.6
    r = int(math.ceil(most)) + 2
    top = lambda a: max(range(a - 2, a + 3), key=lambda i: v[i % len(v)])
    k = np.median([[v[(top(a) + d) % len(v)] for d in range(-r, r + 1)] for a in at], 0)
    c = r
    out = []
    for side in (k[c:], k[c::-1]):                                  # down to the first low place, not further: the piece may be shaded
        low = side[1:int(math.ceil(most)) + 2].min()
        half = (side[0] + low) / 2
        i = int(np.argmax(side <= half))
        out.append(i - 1 + (side[i - 1] - half) / max(side[i - 1] - side[i], 1e-9) if i else most)
    return float(np.clip(0.8 * sum(out) / 2, 0.45, most))           # a small picture smears a joint wider than it is


def even(cuts: list[int], n: float, around: bool) -> list[int]:
    """without the cuts that make a course far narrower than the others: a dark stripe in a board is no joint"""
    cuts = list(cuts)
    while len(cuts) > 3:
        ring = cuts + [cuts[0] + n] if around else cuts
        gaps = np.diff(ring)
        usual = float(np.median(gaps))
        i = int(np.argmin(gaps))
        if gaps[i] > 0.62 * usual:
            break
        cost = {}
        for k in {i, (i + 1) % len(cuts)}:                          # which of its two sides is the wrong one?
            left = cuts[:k] + cuts[k + 1:]
            g = np.diff(left + [left[0] + n] if around else left)
            cost[k] = np.abs(g / usual - np.maximum(np.round(g / usual), 1)).sum()
        del cuts[min(cost, key=cost.get)]
    return cuts


def stands(lum, rgb, joints: str, width: float, wrap: str) -> bool:
    """do the joints run from top to bottom (upright boards) rather than across?"""
    j, t = joint_score(lum, rgb, joints, width, wrap)
    on = np.clip((j - np.median(j)) / max(t - np.median(j), 1e-6), 0, 2)
    across, down = (np.percentile(on.mean(ax), 97) - np.median(on.mean(ax)) for ax in (1, 0))
    return bool(down > 1.4 * across)


def goes_on(g: np.ndarray) -> bool:
    """Does the fine detail along the left border go on at the right one? It does so even where a joint lies on the border, which looks like a break. What all
    columns share does not count: courses meet at the borders of every straight photo of a wall. Of 80 pictures those that repeat are 0.3 to 1 times as alike there
    as neighbours are inside, their cut-outs and nearly all photos 0.2 at most."""
    g = g - g.mean(1, keepdims=True)

    def fine(i):
        v = g[:, i] - g[:, i].mean(0)
        k = np.ones(17) / 17
        return v - np.stack([np.convolve(np.pad(v[:, c], 8, mode="edge"), k, "valid") for c in range(3)], -1)

    def alike(a, b):
        return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum() + 1e-12))

    n = g.shape[1]
    inside = np.median([alike(fine(i), fine(i + 1)) for i in np.linspace(0, n - 2, min(n - 1, 24)).astype(int)])
    return alike(fine(0), fine(-1)) > max(0.3, 0.5 * inside)


def repeats(path: str | Path) -> str:
    """Which way a picture repeats, "both", "x", "y" or "none": opposite borders that fit differ no more than neighbours inside the picture do where it is
    busy. The limits fit 27 game textures of which it is known."""
    im = load_rgb(path, 4096)
    fits = []
    for g in (im, im.transpose(1, 0, 2)):
        inside = np.abs(np.diff(g, axis=1)).mean((0, 2))
        edge = float(np.abs(g[:, 0] - g[:, -1]).mean())
        usual = edge <= 1.3 * float(np.percentile(inside, 90)) + 1e-3
        fits.append(edge <= 1.05 * float(inside.max()) + 1e-3 and (usual or goes_on(g)))
    return {(True, True): "both", (True, False): "x", (False, True): "y"}.get(tuple(fits), "none")


def upright_boards(path: str | Path, joints: str, joint: float | None, wrap: str) -> bool:
    """the same for a picture"""
    wrap = repeats(path) if wrap == "auto" else wrap
    im = load_rgb(path, 4096)
    small = np.asarray(Image.fromarray((im * 255 + 0.5).astype(np.uint8)).resize((S, S), Image.Resampling.BICUBIC), np.float64) / 255
    w = im.shape[1]
    return stands(small @ np.array([0.2126, 0.7152, 0.0722]), small, joints, (joint or max(w / 40, 2)) * S / w, wrap)


def find_rows(lum, rgb, joints, width, wrap, area, uncut=False, ok=None) -> list[Piece]:
    """bricks, planks, shingles: straight courses, cut into units (uncut: long boards, the courses only). ok: what can be seen of them; behind the rest
    (a window, a sign) they go on"""
    n, (x0, y0, x1, y1) = lum.shape[0], area
    up, side = wrap in ("y", "both") and y0 <= 0 and y1 >= n, wrap in ("x", "both") and x0 <= 0 and x1 >= n
    j, t = joint_score(lum, rgb, joints, width, wrap)
    a, b, c, d = int(y0), int(math.ceil(y1)), int(x0), int(math.ceil(x1))
    see = np.zeros((n, n), bool)
    see[a:b, c:d] = True if ok is None else ok[a:b, c:d]
    if not see.any():
        return []
    if ok is not None and not ok.all():
        t = otsu(j[see])

    def seen_mean(v, m, ax, least):                                 # over what can be seen; 0 where hardly anything can
        many = m.sum(ax)
        return np.where(many >= least, (v * m).sum(ax) / np.maximum(many, 1), 0.0), many >= least

    middle = float(np.median(j[see]))
    on = np.clip((j - middle) / max(t - middle, 1e-6), 0, 2)
    r, known = seen_mean(on, see, 1, 0.1 * (d - c))
    r = blur(r[:, None] * np.ones((1, 3)), 0.7, "y" if up else "none")[:, 1]
    r[~known] = 0
    if not known.any():
        return []
    raw = -np.sqrt(((rgb - np.array([int(joints[k:k + 2], 16) / 255 for k in (1, 3, 5)])) ** 2).sum(-1)) if joints.startswith("#") else lum if joints == "light" else -lum
    found = peaks(r, np.median(r[known]) + 0.35 * (np.percentile(r[known], 98) - np.median(r[known])), 5, up)
    found = even(found, y1 - y0, up)
    rows, thick = regular(found, y0, y1, up), half_width(seen_mean(raw, see, 1, 1)[0], found, width / 2 + 1)
    if not rows:
        return []
    ends = [a for a, _ in rows] + ([rows[0][0] + n] if up else [])
    profiles = []
    for y0, y1 in zip(ends, ends[1:]):
        if y1 - y0 < max(4, 2 * thick + 2):
            continue
        ys = np.arange(int(y0 + thick + 1), max(int(y1 - thick), int(y0 + thick + 2))) % n
        cut_, clear_ = seen_mean(on[ys], see[ys], 0, 0.6 * len(ys))
        cut_ = blur(cut_[None] * np.ones((3, 1)), 0.7, "x" if side else "none")[1]
        cut_[~clear_] = 0
        profiles.append((y0, y1, cut_, seen_mean(raw[ys], see[ys], 0, 1)[0], clear_))
    if uncut:                                                       # over the border and on: no end of a board there
        x0, x1 = x0 if x0 > 0 else -1.2 * n, x1 if x1 < n else 2.2 * n
        return [Piece(np.array([[x0, y0 + thick], [x1, y0 + thick], [x1, y1 - thick], [x0, y1 - thick]]) + (0, 0.5)) for y0, y1, *_ in profiles]
    if not profiles:
        return []
    base = [float(np.median(q[m])) if m.any() else 0.0 for *_, q, _, m in profiles]
    clear = np.median(sorted(np.percentile(q, 98) - v for (*_, q, _, m), v in zip(profiles, base) if m.any() or ok is None)[len(profiles) // 2:] or [1.0])   # of the courses whose joints can be seen
    courses, shown = [], [float(m.mean()) * n / (d - c) for *_, m in profiles]
    for (y0, y1, q, *_), v in zip(profiles, base):
        least = v + 0.38 * clear
        k = peaks(q, least, 5, side)
        own = float(np.median(np.diff(k))) if len(k) > 2 else y1 - y0
        courses.append((y0, y1, peaks(q, least, max(5, 0.45 * min(y1 - y0, own)), side)))    # a sliver is no brick, but a smear beside a joint: the clearer one stays
    wide = [half_width(q, k, width / 2 + 1) for (*_, q), (*_, k) in zip([(*p[:2], p[3]) for p in profiles], courses) if len(k) > 1]
    slim = float(np.median(wide)) if wide else thick
    usual = float(np.median(np.concatenate([np.diff(q) for *_, q in courses if len(q) > 1] or [[(x1 - x0) / 6]])))
    good = [i for i, (*_, q) in enumerate(courses) if len(q) >= 0.6 * (x1 - x0) / usual]
    guess = lambda at, sure: sure or ok is not None and not see[int(np.clip((y0 + y1) / 2, 0, n - 1)), int(at) % n]      # a place nobody can see
    out = []
    for i, (y0, y1, q) in enumerate(courses):
        q = [v for v in q if not guess(v, False)]
        like = [k for k in good if (k - i) % 2 == 0 and k != i]
        if len(q) < 0.35 * max(shown[i], 0.25) * (x1 - x0) / usual and like:      # hardly a joint to be seen: every second course has them at the same places
            k = min(like, key=lambda o: abs(o - i))
            cuts = [(v, True) for v, _ in regular(courses[k][2], x0, x1, side, usual)]
        else:
            gaps = np.diff(q)
            own = float(np.median(gaps)) if len(q) >= 4 and shown[i] > 0.6 else usual      # a course that is mostly hidden cannot say how long its bricks are
            if own > usual and np.ptp(gaps) > 0.6 * own:            # long and short ones mixed: half of its joints are hidden, so it cannot say how long its bricks are
                own = usual
            cuts = regular(q, x0, x1, side, own) or [(float(x0), True), (float(x1), True)]
        xs = [a for a, _ in cuts] + ([cuts[0][0] + n] if side else [])
        for k, (a, b) in enumerate(zip(xs, xs[1:])):
            if b - a > 2 * slim + 2:
                corners = np.array([[a + slim, y0 + thick], [b - slim, y0 + thick], [b - slim, y1 - thick], [a + slim, y1 - thick]]) + 0.5
                out.append(Piece(corners, cuts[k][1] or cuts[(k + 1) % len(cuts)][1]))
    return out


def doubtful(pieces: list[Piece], joints: str = "") -> str | None:
    """What to do when too many joints could not be seen: the layout is then a guess, however well the colours fit."""
    guessed = sum(p.guess for p in pieces)
    if len(pieces) < 6 or guessed <= 0.4 * len(pieces):
        return None
    if joints.startswith("bricks"):
        return (f"{guessed} of {len(pieces)} bricks are a guess, because their joints can hardly be seen. Look at the measured picture (guessed bricks are red). If they do not sit on the "
                "real ones, say how the joints look, --rows bricks,light or bricks,dark or \"bricks,#rrggbb\", or give a part that is clearer: --area x0,y0,x1,y1")
    return (f"{guessed} of {len(pieces)} pieces are a guess, because their joints can hardly be seen: the layout is probably wrong. Look at the measured picture (guessed pieces "
            "are red). If they do not sit on the real ones, measure again with the other kind of joint (light / dark) or its colour as seen in the original, --rows \"#rrggbb\"; "
            "if that does not help, write the rows yourself (patina guide, 'A recipe')")


# ------------------------------------------------------------------------------------------------ spots and lines


def find_spots(lum, what: str, radii: tuple[float, float], wrap: str) -> list[tuple[float, float, float, float]]:
    """round spots, darker or lighter than what is round them: (x, y, radius, how much), the clearest first"""
    v, n = (-lum if what == "dark" else lum), lum.shape[0]
    rs = np.geomspace(radii[0], radii[1], max(int(round(4 * math.log2(radii[1] / radii[0]))), 1) + 1)
    best, size = np.full((n, n), -1.0), np.zeros((n, n))
    for r in rs:
        s = r / math.sqrt(2)
        a = blur(v, s, wrap) - blur(v, 1.6 * s, wrap)
        up = a > best
        best, size = np.where(up, a, best), np.where(up, r, size)
    top = (extreme(best, 3, np.maximum, wrap) == best) & (best > 0)
    ys, xs = np.nonzero(top)
    calm = np.median(best)
    least = max(calm + 5 * 1.4826 * np.median(np.abs(best - calm)), 0.3 * np.sort(best[top])[-min(4, len(ys))] if len(ys) else 1, 0.02)
    big = pad3(blur(v, 0.9, wrap), wrap)
    out = []
    for y, x in sorted(zip(ys, xs), key=lambda p: -best[p]):
        r, b = size[y, x], best[y, x]
        if b < least or any(math.hypot(dist(x, a, n, wrap, "x"), dist(y, c, n, wrap, "y")) < 0.9 * (r + q) for a, c, q, _ in out):
            continue
        # a line goes on at two sides opposite each other; a shadow or a stain at one side is fine
        t = np.arange(24) * math.pi / 12
        ring = np.array([big[int(round(y + n + 1.9 * r * math.sin(k))), int(round(x + n + 1.9 * r * math.cos(k)))] for k in t])
        mid = big[y + n - 1:y + n + 2, x + n - 1:x + n + 2].mean()
        if np.minimum(ring[:12], ring[12:]).max() < mid - 0.62 * (mid - np.median(ring)):
            out.append((float(x) + 0.5, float(y) + 0.5, float(r), float(b)))
        if len(out) >= 400:
            break
    return out


def pad3(v, wrap):
    n = v.shape[0]
    return np.pad(np.pad(v, ((n, n), (0, 0)), mode=pad_mode(wrap, 0)), ((0, 0), (n, n)), mode=pad_mode(wrap, 1))


def dist(a, b, n, wrap, ax):
    d = abs(a - b)
    return min(d, n - d) if wrap in (ax, "both") else d


def thin(m: np.ndarray) -> np.ndarray:
    """one pixel wide middle lines (Zhang and Suen)"""
    m = np.pad(m, 1)
    while True:
        gone = False
        for step in (0, 1):
            p = [np.roll(m, (-dy, -dx), (0, 1)) for dy, dx in ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))]
            b = sum(q.astype(int) for q in p)
            a = sum((~p[i] & p[(i + 1) % 8]).astype(int) for i in range(8))
            c = ~(p[0] & p[2] & p[4]) & ~(p[2] & p[4] & p[6]) if step == 0 else ~(p[0] & p[2] & p[6]) & ~(p[0] & p[4] & p[6])
            k = m & (b >= 2) & (b <= 6) & (a == 1) & c
            if k.any():
                m, gone = m & ~k, True
        if not gone:
            return m[1:-1, 1:-1]


def level_lines(lum, wrap: str) -> list[float]:
    """Heights (0..1) of thin dark lines that run level across the whole picture: joints between pours, boards of a form, seams of sheets.
    Each may be far too faint to see in one place; along the whole width it stands out of its neighbours above and below."""
    n = lum.shape[0]
    pad = np.pad(lum, ((4, 4), (0, 0)), mode=pad_mode(wrap, 0))
    rows = {k: pad[4 + k:n + 4 + k] for k in (-4, -3, -2, 2, 3, 4)}
    d = np.clip(np.median(np.stack(list(rows.values())), 0) - lum, -0.08, 0.08)      # one black spot must not make a line
    mean = lum.mean(1)
    both = np.minimum(*(np.median(np.stack([rows[s * k].mean(1) for k in (2, 3, 4)]), 0) - mean for s in (-1, 1)))      # the border between two colours is no line
    parts = d.reshape(n, 16, n // 16).mean(-1)                      # sixteen stretches: in nearly all of them it must be there
    sure = parts.mean(1) / (parts.std(1) / 4 + 0.25 * np.median(parts.std(1)) + 1e-5)
    here = (parts > 0.25 * parts.mean(1, keepdims=True)).mean(1)
    usual = 1.48 * np.median(np.abs(sure - np.median(sure))) + 1e-6
    out = []
    for y in np.argsort(-sure):
        if sure[y] < max(4.5 * usual, 2.4) or len(out) == 8:
            break
        if here[y] >= 0.8 and both[y] > 0.35 * d[y].mean() and all(abs(y - q) > 5 for q in out) and (wrap in ("y", "both") or 4 <= y < n - 4):
            out.append(int(y))
    return sorted((y + 0.5) / n for y in out)


def real_width(v, line, way, wrap: str) -> float:
    """Width of a line in pixels, also below one: the darkness across it all together, over that of the darkest there is (v: high = on the line)"""
    n = v.shape[0]
    a, k = np.array(line), way[tuple(np.array(line).T)] * math.pi / 16
    t = np.arange(-6, 7)
    y, x = (np.rint(a[:, i][:, None] + t * s[:, None]).astype(int) for i, s in ((0, np.cos(k)), (1, -np.sin(k))))
    y, x = (y % n, x % n) if wrap == "both" else (np.clip(y, 0, n - 1), np.clip(x, 0, n - 1))
    across = v[y, x].mean(0)                                        # the mean over the whole line: grain cancels out
    beside = np.median(across[np.abs(t) >= 4])
    return float(np.clip(across[np.abs(t) <= 3] - beside, 0, None).sum() / max(np.percentile(v, 99.7) - beside, 1e-3))


def scrambled(v: np.ndarray, seed: int) -> np.ndarray:
    """the same grain, clouds and brightnesses without anything drawn: the waves of the picture, each moved to another place"""
    soft = blur(v, 4.0)
    grain = v - soft
    most = 3.7 * np.median(np.abs(grain)) + 1e-6                    # 2.5 times the usual: what stands out more is a thing, not grain
    v = soft + np.clip(grain, -most, most)
    r = np.fft.fft2(np.random.default_rng(seed).normal(size=v.shape))
    w = np.fft.ifft2(np.abs(np.fft.fft2(v - v.mean())) * r / np.maximum(np.abs(r), 1e-12)).real
    out = np.empty(v.size)
    out[np.argsort(w.ravel())] = np.sort(v.ravel())
    return out.reshape(v.shape)


def find_lines(lum, what: str, width: float, wrap: str, shortest: float) -> list[tuple[np.ndarray, float]]:
    """thin lines, darker or lighter than both sides: (points of the middle line, width), the clearest and longest first.
    Grain has rows of dark spots too: only what is clearer than all that is found in scrambled copies of the picture counts."""
    chance = max((q[0] for s in (1, 2) for q in trace(scrambled(lum, s), what, width, "both", shortest)), default=0.0)
    return [q[1:] for q in trace(lum, what, width, wrap, shortest) if q[0] > chance]


def trace(lum, what: str, width: float, wrap: str, shortest: float) -> list[tuple[float, np.ndarray, float]]:
    """(how clear, points of the middle line, width)"""
    v, n = (-lum if what == "dark" else lum), lum.shape[0]
    pad = 24                                                        # a long, narrow filter in 16 directions: grain and spots do not answer to it
    big = np.pad(np.pad(v, ((pad, pad), (0, 0)), mode=pad_mode(wrap, 0)), ((0, 0), (pad, pad)), mode=pad_mode(wrap, 1))
    m = big.shape[0]
    fy, fx = np.meshgrid(2 * math.pi * np.fft.fftfreq(m), 2 * math.pi * np.fft.fftfreq(m), indexing="ij")
    f = np.fft.fft2(big)
    best, way = np.zeros((n, n)), np.zeros((n, n), int)
    rough = np.sqrt(blur((v - blur(v, 2.5, wrap)) ** 2, 9.0, wrap))    # grain has dark spots of its own: a line counts by how far it stands out of what is round it
    rough = 1 / (rough + 0.5 * np.median(rough) + 1e-6)
    for sc in np.geomspace(0.9, max(width / 2.2, 1.0), 3 if width > 3 else 2):
        for k in range(16):
            c, d = math.cos(k * math.pi / 16), math.sin(k * math.pi / 16)
            al, ac = fx * c + fy * d, -fx * d + fy * c
            a = np.fft.ifft2(f * sc ** 1.5 * ac ** 2 * np.exp(-0.5 * ((sc * ac) ** 2 + (5.0 * al) ** 2))).real[pad:pad + n, pad:pad + n] * rough
            w = a > best
            best, way = np.where(w, a, best), np.where(w, k, way)
    clearance = np.zeros((n, n))                                    # darker than both sides, not the border between two colours
    for k in range(16):
        c, d = math.cos(k * math.pi / 16), math.sin(k * math.pi / 16)
        al, ac = fx * c + fy * d, -fx * d + fy * c
        s = f * np.exp(-0.5 * ((0.8 * ac) ** 2 + (5.0 * al) ** 2))
        reach = max(width, 2.0) + 1.0
        a, b1, b2 = (np.fft.ifft2(s * np.exp(1j * q * ac)).real[pad:pad + n, pad:pad + n] for q in (0, reach, -reach))
        clearance = np.where(way == k, a - np.maximum(b1, b2), clearance)
    best = np.where(clearance > 0.25 * np.percentile(clearance[best > np.percentile(best, 95)], 75), best, 0)
    noise, clear = np.median(best), np.percentile(best, 99.5)
    hi, lo = max(np.percentile(best, 95), 2.6 * noise, 0.45 * clear), max(np.percentile(best, 88), 1.7 * noise, 0.22 * clear)
    ridge = np.zeros((n, n), bool)                                  # only the crest: higher than both neighbours across the line
    b = np.pad(best, 1, mode="edge")
    for k in range(16):
        dy, dx = int(round(math.cos(k * math.pi / 16))), int(round(-math.sin(k * math.pi / 16)))
        ridge |= (way == k) & (best >= b[1 + dy:n + 1 + dy, 1 + dx:n + 1 + dx]) & (best >= b[1 - dy:n + 1 - dy, 1 - dx:n + 1 - dx])
    m = ridge & (best > lo)
    m = extreme(m.astype(np.uint8), 1, np.maximum, wrap).astype(bool) & (best > lo)
    on = m & (best > hi)
    while True:                                                    # weak places count when they hang on strong ones
        grown = m & extreme(on.astype(np.uint8), 1, np.maximum, wrap).astype(bool)
        if (grown == on).all():
            break
        on = grown
    sk = thin(on)
    pix = {(int(y), int(x)) for y, x in zip(*np.nonzero(sk))}
    near = lambda p: [(p[0] + dy, p[1] + dx) for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)) if (p[0] + dy, p[1] + dx) in pix]
    for _ in range(2):                                              # short side twigs are grain
        for e in [p for p in pix if len(near(p)) == 1]:
            twig = [e]
            while len(twig) < 7:
                q = [a for a in near(twig[-1]) if a not in twig]
                if len(q) != 1:
                    break
                twig.append(q[0])
            if len(near(twig[-1])) > 2:
                pix.difference_update(twig[:-1])
    left, out = set(pix), []
    for start in sorted(pix, key=lambda p: (len(near(p)) == 2, p)):
        while start in left or any(q in left for q in near(start)):
            line, p = [start], start
            left.discard(start)
            while True:
                q = [a for a in near(p) if a in left]
                if not q:
                    break
                if len(line) > 1:                                  # straight on where it forks
                    d = (p[0] - line[-2][0], p[1] - line[-2][1])
                    q.sort(key=lambda a: -((a[0] - p[0]) * d[0] + (a[1] - p[1]) * d[1]) / math.hypot(a[0] - p[0], a[1] - p[1]))
                p = q[0]
                left.discard(p)
                line.append(p)
            if len(line) >= 4:
                out.append(line)
            if len(line) < 2:
                break
    out = join(out)
    done, dark = [], v - blur(v, 4.0, wrap)
    grain = float(np.median(np.abs(dark))) * 1.48 + 1e-6
    for line in out:
        a = np.array(line)
        strong = best[a[:, 0], a[:, 1]].mean()
        sure = dark[a[:, 0], a[:, 1]].mean() / grain * math.sqrt(len(line))      # chance makes short dark rows, not long ones
        if len(line) >= shortest and strong > 0.8 * hi and sure > 4.5:
            q = a[:, ::-1] + 0.5
            for _ in range(4):                                      # the steps of the pixels out
                q[1:-1] = 0.25 * q[:-2] + 0.5 * q[1:-1] + 0.25 * q[2:]
            done.append((sure, simplify(q, 0.8), max(real_width(v, line, way, wrap), 0.05)))
    return sorted(done, key=lambda q: -q[0])


def join(lines: list[list]) -> list[list]:
    """lines that go on in one another, end to end and without a sharp turn, made one"""
    def heading(q):                                                 # of the last pixels, outwards
        a = q[max(len(q) - 8, 0)]
        d = (q[-1][0] - a[0], q[-1][1] - a[1])
        return d[0] / (math.hypot(*d) or 1), d[1] / (math.hypot(*d) or 1)
    lines = sorted(lines, key=len, reverse=True)
    i = 0
    while i < len(lines):
        found = None
        for a in (lines[i], lines[i][::-1]):
            h = heading(a)
            for k in range(len(lines)):
                for b in (lines[k], lines[k][::-1]) if k != i else ():
                    if math.hypot(a[-1][0] - b[0][0], a[-1][1] - b[0][1]) < 3.7:
                        g = heading(b[::-1])
                        turn = -(h[0] * g[0] + h[1] * g[1])
                        if turn > (found[0] if found else 0.6):
                            found = (turn, k, a + b)
        if found:
            lines[i] = found[2]
            del lines[found[1]]
            i -= found[1] < i
        else:
            i += 1
    return lines


# ------------------------------------------------------------------------------------------------ the whole


@dataclass
class Measured:
    name: str
    size: tuple[int, int]
    wrap: str
    cells: int
    tables: dict = field(default_factory=dict)      # name -> (cells, colour?, brightness?, comment)
    colours: list = field(default_factory=list)     # {"hex", "share_pct", "where", "name"}
    pieces: list = field(default_factory=list)
    spots: list = field(default_factory=list)
    lines: list = field(default_factory=list)
    piece_color: list = field(default_factory=list)
    mean: tuple = ()
    steps: list = field(default_factory=list)       # (share of the surface that is darker, "#rrggbb"), dark to light
    notes: list = field(default_factory=list)
    rgb: np.ndarray | None = None
    units: int = 256
    mark: np.ndarray | None = None                  # linear colour of painted markings
    wants_lines: bool = False                       # they were asked for: m_lines is written even if there are none
    wants_marks: bool = False
    level: list | None = None                       # heights of level joints, None: not asked for
    wants_spots: bool = False
    turns: int = 0                                  # quarter turns to the right that set it up again (--upright)
    joints: str = ""
    wall: object = None                             # patina/preview/bricks.py, Colours: --rows bricks
    course: float = 0.0                             # height of a course, a fraction of the picture


def where(t: np.ndarray) -> str:
    """in words: where a table of shares is high"""
    a = np.stack([[c.mean() for c in np.array_split(r, 3, 1)] for r in np.array_split(t, 3, 0)])
    if a.max() < 1.35 * a.mean() + 1e-6:
        return "everywhere"
    rows, cols = a.mean(1), a.mean(0)
    if rows.max() > 1.5 * np.median(rows) and cols.max() < 1.5 * np.median(cols):
        return f"mostly in the {WHERE_Y[int(rows.argmax())]} third"
    if cols.max() > 1.5 * np.median(cols) and rows.max() < 1.5 * np.median(rows):
        return f"mostly in the {WHERE_X[int(cols.argmax())]} third"
    y, x = np.unravel_index(int(a.argmax()), a.shape)
    return "most in the middle" if (y, x) == (1, 1) else f"most at the {WHERE_Y[y]} {WHERE_X[x]}".replace("middle left", "left").replace("middle right", "right").replace("top middle", "top").replace("bottom middle", "bottom")


def measure(path: str | Path, *, wrap: str = "both", cells: int | None = None, shares: dict | None = None, pieces: str | None = None, rows: str | None = None,
            joint: float | None = None, seeds: list | None = None, spots: str | None = None, radius: tuple | None = None, lines: str | None = None,
            line_width: float | None = None, colours: int = 5, area: tuple | None = None, uncut: bool = False,
            without: list | None = None, upright: bool = False, marks: bool = False, level: bool = False) -> Measured:
    """See the module text. Lengths and places in ``seeds``, ``joint``, ``radius``, ``line_width``, ``area`` are pixels of the original. wrap: which way it
    repeats; "auto" looks at its borders."""
    im = load_rgb(path, 4096)
    if wrap == "auto":
        wrap = repeats(path)
    h, w = im.shape[:2]
    if upright:                                                     # lay it down: a quarter turn to the left
        im, wrap = np.rot90(im), {"x": "y", "y": "x"}.get(wrap, wrap)
        lay = lambda b: (b[1], w - b[2], b[3], w - b[0])
        area, without, seeds = lay(area) if area else None, [lay(b) for b in without or []], [(y, w - x) for x, y in seeds or []]
        h, w = w, h
    small = np.asarray(Image.fromarray((im * 255 + 0.5).astype(np.uint8)).resize((S, S), Image.Resampling.BOX if min(h, w) >= S else Image.Resampling.BICUBIC), np.float64) / 255
    lin = linear(small)
    lum = small @ np.array([0.2126, 0.7152, 0.0722])
    px = S / w                                                      # pixels of the copy per pixel of the original
    box = (0.0, 0.0, float(S), float(S)) if area is None else tuple(float(np.clip(v * k, 0, S)) for v, k in zip(area, (px, S / h, px, S / h)))
    within = lambda x, y: box[0] <= x % S <= box[2] and box[1] <= y % S <= box[3]
    n = min(cells or min(w, h) // MIN_CELL, min(w, h) // MIN_CELL, MAX_CELLS)
    out = Measured(Path(path).stem, (w, h), wrap, max(n, 1), rgb=small, units=w)
    n = out.cells
    exact = linear(np.asarray(im, np.float64))
    if upright:
        out.turns = 1
        out.notes.append("everything was measured lying on its side (the picture too): build the material with rows that run across, then turn every map "
                         "back with rotate90(x, turns=m_turns)")
    elif rows and not rows.startswith("bricks") and stands(lum, small, rows, (joint or max(w / 40, 2)) * px, wrap):
        out.notes.append("the joints run from top to bottom, not across: measure again with --upright")
    if h != w:
        exact = exact[((np.arange(w) + 0.5) / w * h).astype(int)]
        out.notes.append(f"the original is {w} x {h}: it was measured as a square, so y counts to {w} as well")
    ok = np.ones((S, S), bool)                                      # what counts: not the windows, signs and other things the user takes out
    for a, b, c, d in without or []:
        ok[max(int(b * S / h), 0):int(math.ceil(d * S / h)), max(int(a * px), 0):int(math.ceil(c * px))] = False
    if not ok.any():
        ok[:] = True
    whole_ok = ok
    if not ok.all():
        small = np.where(ok[..., None], small, around(small, ok, 12, wrap))      # they take the colour of what is round them
        lin, lum = linear(small), small @ np.array([0.2126, 0.7152, 0.0722])
    out.mean = tuple(lin[ok].mean(0))
    out.tables["m_color"] = (stored(table(cut(exact, n)) if ok.all() else by_part(lin, ok, n, 0.3, wrap)), True, False, "colour of each area; use it as the albedo to start with, times detail")
    whole = small
    mark, colour = marking(_lab(small), lin, wrap, ok)
    out.wants_marks = marks
    if mark is not None and not marks:
        out.notes.append(f"{100 * mark.mean():.0f} % of the picture is {hex_of(stored(colour))}, far from all the rest: painted lines or letters? --marks measures them apart from the ground")
    elif mark is not None:
        k = max(min(w // 2, 4 * cells if cells else MAX_MARK, MAX_MARK, S // 2), n)
        out.mark = colour
        ok = ok & (extreme(mark.astype(np.uint8), 2, np.maximum, wrap) == 0)      # everything below describes the ground: beneath the paint it goes on as beside it
        small = np.where(ok[..., None], small, around(small, ok, 8, wrap))
        lin, lum = linear(small), small @ np.array([0.2126, 0.7152, 0.0722])
        out.tables["m_mark"] = (table(cut(mark.astype(np.float64), k)), False, False, f"painted lines and letters, {hex_of(stored(colour))} = m_mark_color ({100 * mark.mean():.0f} % of the picture): "
                                                                                     "m_mark.smoothstep(0.4, 0.6) has their outline; area= of rub_off")
    fine = lum - blur(lum, 1.5, wrap)
    busy = np.sqrt(table(cut(fine ** 2, n)) if ok.all() else by_part(np.repeat(fine[..., None] ** 2, 3, 2), ok, n, 0.5, wrap)[..., 0])
    top = max(float(np.percentile(busy, 98)), 1e-6)
    out.tables["m_busy"] = (np.clip(busy / top, 0, 1), False, False, "how strong the fine contrast is there (0 calm, 1 the busiest area): cracks, wear, rough parts")
    tone = np.median(cut(lum, n), axis=(1, 3))
    out.tables["m_tone"] = (tone, False, True, "brightness of each area without its small dark spots, linear light")
    # the main colours and where each of them is
    pal = material_colors(whole, colours)
    want = np.array([[int(c["hex"][i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in pal])
    lab, seen = _lab(small), _lab(whole)
    near = ((seen[:, :, None] - _lab(want[None])[0]) ** 2).sum(-1).argmin(-1)
    for i, c in enumerate(pal, 1):
        t = table(cut((near == i - 1).astype(np.float64), n))
        out.colours.append({**c, "name": f"m_c{i}", "where": where(t)})
        out.tables[f"m_c{i}"] = (t, False, False, f"share of {c['hex']} ({c['share_pct']:.0f} % of the picture, {where(t)})")
    for name, hexes in (shares or {}).items():
        t = table(cut(_like(seen, whole, hexes, pal), n))
        out.tables[f"m_{name}"] = (t, False, False, f"share of {hexes} ({100 * t.mean():.0f} % of the picture, {where(t)})")
    if pieces or rows:
        jw = (joint or max(w / 40, 2)) * px
        out.joints = pieces or rows
        if rows and rows.startswith("bricks"):
            _wall(out, im, rows.partition(",")[2], wrap, area, without, cells, lambda joints: find_rows(lum, small, joints, jw, wrap, box, uncut, None if whole_ok.all() else whole_ok))
        elif rows:
            out.pieces = find_rows(lum, small, rows, jw, wrap, box, uncut, None if whole_ok.all() else whole_ok)
        else:
            out.pieces = [p for p in find_pieces(lum, small, pieces, jw, wrap, [(x * px, y * S / h) for x, y in seeds or []]) if within(*p.pts.mean(0))]
        if rows and (doubt := doubtful(out.pieces, rows)):
            out.notes.append(doubt)
        if out.pieces:
            mask = draw(out.pieces, wrap)
            inner = mask & (extreme(mask.astype(np.uint8), 1, np.minimum, wrap) > 0)
            out.tables["m_piece_color"] = (stored(by_part(lin, inner if inner.any() else mask, n, wrap=wrap)), True, False, "colour of the pieces only, the joints left out")
            owner = number(out.pieces, wrap)
            seam = np.zeros((S, S), bool)                           # joints thinner than a pixel of the copy: the darkest or lightest of the pixels along them
            for ax in (0, 1):
                seam |= owner != np.roll(owner, 1, ax)
            between = ~mask if (~mask).mean() > 0.03 else ~mask | seam
            middle = between & (extreme(between.astype(np.uint8), 1, np.minimum, wrap) > 0)      # without the shadows and smears along the edges
            if middle.sum() > 0.25 * between.sum():
                between = middle
            out.tables["m_joint_color"] = (stored(by_part(lin, between & ok, n, 0.05, wrap)), True, False, "colour between the pieces only")
            if out.wall:
                out.tables["m_piece_color"] = (stored(out.wall.clay), True, False, "colour of the bricks only, fine enough to show how each of them changes; no joints, no light")
                out.tables["m_film"] = (out.wall.film, False, False, "where mortar sits on the bricks: cut it with smoothstep and some noise, its borders are torn, not soft")
                out.tables["m_joint_color"] = (stored(out.wall.bed), True, False, "colour of the mortar only, without the shadows on it")
        else:
            owner = None
            out.notes.append("no bricks were found: say how the joints look, --rows bricks,light or bricks,dark or \"bricks,#rrggbb\"" if (rows or "").startswith("bricks") else "no pieces were found: try the other kind of joint (light / dark), its colour (#rrggbb), or --seeds with one point per piece")
    else:
        owner = None
    # what lies on top, how much of it is gone, and what is beneath
    lost, top_mask = coats(lab, owner, wrap, ok)
    t = table(cut(lost, n)) if owner is None else by_part(np.repeat(lost[..., None], 3, 2), (owner > 0) & ok, n, wrap=wrap)[..., 0]
    out.tables["m_skin"] = (stored(by_part(lin, top_mask, n, wrap=wrap)), True, False, "colour of what lies on top (paint, the clean surface), without the damaged and dirty spots")
    out.tables["m_lost"] = (t, False, False, f"share of the area where something else shows: worn off, dirty, broken ({100 * t.mean():.0f} % of the picture, {where(t)}); for "
                                             "density= of peel_off and rub_off")
    out.tables["m_under"] = (stored(by_part(lin, lost > 0.6 if owner is None else (lost > 0.6) & (owner > 0), n, 0.06, wrap)), True, False, "colour of what shows there")
    if owner is not None:
        for i in range(1, len(out.pieces) + 1):
            one = owner == i
            two = one & top_mask
            out.piece_color.append(hex_of(stored(out.wall.each[i - 1] if out.wall else lin[two if two.sum() > 3 else one if one.any() else top_mask].mean(0))))
    out.steps = brightness_steps(lin, lum, ok if owner is None or (owner > 0).mean() < 0.2 else ok & (owner > 0))
    out.level = level_lines(lum, wrap) if level else None
    out.wants_spots = bool(spots)
    if spots:
        lo, hi = radius or (max(1.2, w / 150), w / 20)
        out.spots = find_spots(lum, spots, (max(lo * px, 1.0), max(hi * px, 1.5)), wrap)
        out.spots = [q for q in out.spots if within(*q[:2]) and all(abs(q[1] / S - y) > 0.015 for y in out.level or [])]      # what lies on a level joint belongs to it
    if lines:
        out.wants_lines = True
        out.lines = find_lines(lum, lines, (line_width or w / 60) * px, wrap, max(S / 24, 6))
        out.lines = [q for q in out.lines if within(*q[0].mean(0))][:300]
    return out


def _wall(out: Measured, im, joints: str, wrap: str, area, without, cells, straight) -> None:
    """--rows bricks: its bricks and what the node bricks needs to look like them. joints: "" = found by themselves, else as for --rows, laid by straight()"""
    from patina.preview import bricks as B

    h, w = im.shape[:2]
    k = B.MOST / max(h, w) if max(h, w) > B.MOST else max(768 / max(h, w), 1.0)
    H, W = max(round(h * k), 1), max(round(w * k), 1)
    a = np.asarray(Image.fromarray((im * 255 + 0.5).astype(np.uint8)).resize((W, H), Image.Resampling.LANCZOS), np.float64) / 255
    ok = np.ones((H, W), bool)
    for x0, y0, x1, y1 in without or []:
        ok[max(int(y0 * k), 0):math.ceil(y1 * k), max(int(x0 * k), 0):math.ceil(x1 * k)] = False
    if not ok.any():
        ok[:] = True
    side, up, x, y = wrap in ("x", "both"), wrap in ("y", "both"), 0, 0
    seen = a
    if not ok.all():                                                # the wall goes on behind them: no joints there, so they are laid at the usual lengths
        near = B.soften(np.dstack([a * ok[..., None], ok]), 0.02 * W, side, up)
        seen = np.where(ok[..., None], a, np.clip((near[..., :3] + 1e-4 * a[ok].mean(0)) / (near[..., 3:] + 1e-4), 0, 1))
    if joints:
        out.pieces = straight(joints)
        if out.pieces:
            boxes = np.array([[*p.pts.min(0), *p.pts.max(0)] for p in out.pieces]) * np.array([W, H, W, H]) / S
            course = float(np.median(boxes[:, 3] - boxes[:, 1])) + 0.012 * W
            wall = B.Wall(boxes, np.ones(len(boxes)), course, 0.0, 0.012 * W, np.zeros((H, W)))
            on = B.places(wall, H, W, side, up)[0] > 0
            wall.mortar = B.Look(B.lab(seen)).like(~on, on)
    else:
        part = seen
        if area is not None:
            x, y, x1, y1 = (int(np.clip(v * k, 0, m)) for v, m in zip(area, (W, H, W, H)))
            side, up = side and x <= 0 and x1 >= W, up and y <= 0 and y1 >= H
            part = seen[y:y1, x:x1]
        wall = B.find(part, side, up) if min(part.shape[:2]) >= 48 else None
        if wall:
            wall.boxes += (x, y, x, y)
            whole = np.full((H, W), -4.0)
            whole[y:y + part.shape[0], x:x + part.shape[1]] = wall.mortar
            wall.mortar = whole
            scale = np.array([S / W, S / H])
            for (x0, y0, x1, y1), sure in zip(wall.boxes, wall.sure):
                out.pieces.append(Piece(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) * scale, bool(sure < B.SURE)))
    if out.pieces:
        if area is not None:
            inside = np.zeros((H, W), bool)
            inside[int(max(area[1], 0) * k):math.ceil(area[3] * k), int(max(area[0], 0) * k):math.ceil(area[2] * k)] = True
            ok = ok & inside if (ok & inside).any() else ok
        out.wall, out.course = B.colours(a, wall, wrap in ("x", "both"), wrap in ("y", "both"), ok, min(cells or 96, 96), min(cells or 24, 24)), wall.course / H
        if out.wall.light > 0.25:
            out.notes.append(f"one side of the bricks is {100 * (math.exp(out.wall.light) - 1):.0f} % brighter than the other, on nearly all of them: that is light, not colour, and was taken out of the colours")


def _lab(v):
    lms = np.cbrt(linear(v) @ np.array([[0.4122, 0.2119, 0.0883], [0.5363, 0.6807, 0.2817], [0.0515, 0.1074, 0.6300]]))
    return lms @ np.array([[0.2105, 1.9780, 0.0259], [0.7936, -2.4286, 0.7828], [-0.0041, 0.4506, -0.8087]]) * [0.3, 1.0, 1.0]


def _like(lab, rgb, hexes: str, pal) -> np.ndarray:
    """1 where a pixel is nearer to one of these colours than to the other main colours"""
    want = _lab(np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in hexes.split(",")])[None])[0]
    rest = _lab(np.array([[int(c["hex"][i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in pal])[None])[0]
    rest = rest[np.sqrt(((rest[:, None] - want) ** 2).sum(-1)).min(1) > 0.03]
    d = lambda c: np.sqrt(((lab[:, :, None] - c) ** 2).sum(-1)).min(-1)
    if not len(rest):
        return np.ones(lab.shape[:2])
    a, b = d(want), d(rest)
    return np.clip(0.5 + (b - a) / np.maximum(a + b, 1e-6), 0, 1).round(2)


def marking(lab, lin, wrap: str, ok) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Painted lines and letters: areas with a clear border whose colour is far from that of all the rest. (None, None): there are none"""
    soft = np.stack([blur(lab[..., k], 1.2, wrap) for k in range(3)], -1)
    usual = np.median(soft[ok], 0)
    far = np.sqrt((((soft - usual) * np.array([1.0, 1.4, 1.4])) ** 2).sum(-1))      # _lab() counts brightness less already
    spread = float(np.median(far[ok]))
    level = max(otsu(far[ok]), 3 * spread, 0.6 * float(np.percentile(far[ok], 99.5)))
    m = (far > level) & ok
    m = without_specks(m, 0.002 * m.size, wrap) if m.any() else m
    if not 0.01 < m.mean() < 0.4 or np.median(far[m]) < max(8 * spread, 0.07):
        return None, None
    rest = ok & ~m
    if np.percentile(far[rest], 97) > 0.5 * level:                  # it runs over into the rest: wear or dirt, not paint
        return None, None
    core = extreme(m.astype(np.uint8), 1, np.minimum, wrap).astype(bool)
    return m, np.median(lin[core if core.any() else m], 0)


def coats(lab: np.ndarray, owner: np.ndarray | None, wrap: str, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """how surely a pixel is not the main surface of its piece (0..1), and where the main surface is. ok: the pixels that count.
    The main surface of a piece is its commonest kind of colour; without pieces, the commonest one of the wide area round the pixel."""
    lab = lab * [2.2, 1.0, 1.0]                                     # paint and what is under it differ in brightness first
    rng = np.random.default_rng(3)
    flat = lab[ok]
    c = flat[rng.integers(0, len(flat), 1)]
    some = flat[rng.integers(0, len(flat), 4000)]
    for _ in range(7):                                              # the start: colours as far from each other as there are
        d = ((some[:, None] - c) ** 2).sum(-1).min(1)
        c = np.concatenate([c, some[[np.argsort(d)[int(0.985 * len(d))]]]])
    for _ in range(12):
        near = ((some[:, None] - c) ** 2).sum(-1).argmin(1)
        c = np.array([some[near == i].mean(0) if (near == i).any() else c[i] for i in range(len(c))])
    kind = ((lab[:, :, None] - c) ** 2).sum(-1).argmin(-1)
    size = np.bincount(kind.ravel(), minlength=len(c)).astype(float)
    group = np.arange(len(c))
    for a, b in sorted(((a, b) for a in range(len(c)) for b in range(a)), key=lambda q: np.sum((c[q[0]] - c[q[1]]) ** 2)):
        ga, gb = group[a], group[b]                                 # shades of one colour are one kind
        mid = lambda g: (c[group == g] * size[group == g][:, None]).sum(0) / max(size[group == g].sum(), 1)
        if ga != gb and np.linalg.norm(mid(ga) - mid(gb)) < 0.075:
            group[group == ga] = gb
    kind = group[kind]
    names = np.unique(group)
    if owner is None:
        share = np.stack([blur((kind == g).astype(float), S / 14, wrap) for g in names], -1)
        main = names[share.argmax(-1)]
    else:
        main = np.full(kind.shape, names[np.argmax([size[group == g].sum() for g in names])])
        count = np.stack([np.bincount(owner.ravel(), weights=((kind == g) & ok).ravel(), minlength=owner.max() + 1) for g in names], -1)
        main = np.where(owner > 0, names[count.argmax(-1)][owner], main)
    want = lab.copy()
    for g in names:                                                 # its colour changes slowly from place to place
        m = ((kind == g) & ok).astype(float)
        if not m.any():                                             # only in what was left out
            continue
        w = blur(m, 9, wrap) + 1e-4 * m.mean()
        ref = np.stack([blur(lab[..., k] * m, 9, wrap) + 1e-4 * (lab[..., k] * m).mean() for k in range(3)], -1) / w[..., None]
        want = np.where((main == g)[..., None], ref, want)
    d = np.sqrt(((lab - want) ** 2).sum(-1))
    lost = np.clip((d - 0.05) / 0.07, 0, 1) * ok
    return lost, (lost < 0.4) & ok & (True if owner is None else owner > 0)


def brightness_steps(lin: np.ndarray, lum: np.ndarray, ok: np.ndarray) -> list[tuple[float, str]]:
    """The range of colours from dark to light. The darkest tenth is left out: shadows and gaps, not colour."""
    v, c = lum[ok], lin[ok]
    order = np.argsort(v, kind="stable")
    n = len(order)
    out = []
    for at, a, b in ((0.0, 0.10, 0.18), (0.2, 0.22, 0.34), (0.45, 0.42, 0.56), (0.7, 0.64, 0.78), (0.88, 0.84, 0.92), (1.0, 0.96, 1.0)):
        out.append((at, hex_of(stored(c[order[int(a * n):max(int(b * n), int(a * n) + 1)]].mean(0)))))
    return out


def number(ps: list[Piece], wrap: str) -> np.ndarray:
    """which piece a pixel belongs to, counted from 1; 0 = none"""
    return draw(ps, wrap, True)


def draw(ps: list[Piece], wrap: str, numbered: bool = False) -> np.ndarray:
    im = Image.new("I" if numbered else "L", (S, S), 0)
    g = ImageDraw.Draw(im)
    for i, p in enumerate(ps, 1):
        for sx in ((-S, 0, S) if wrap in ("x", "both") else (0,)):
            for sy in ((-S, 0, S) if wrap in ("y", "both") else (0,)):
                q = p.pts + (sx, sy)
                if q[:, 0].max() > 0 and q[:, 0].min() < S and q[:, 1].max() > 0 and q[:, 1].min() < S:
                    g.polygon([tuple(v - 0.5) for v in q], fill=i if numbered else 1)
    return np.asarray(im).copy() if numbered else np.asarray(im) > 0


# ------------------------------------------------------------------------------------------------ what comes out


def cells_of(ps: list[Piece], wrap: str) -> np.ndarray:
    """left, top, right, bottom of pieces that stand in rows, the joints between them shared out: each reaches to the middle of the joint beside it. Where the
    picture repeats the neighbour may be on its other side. Beside a gap that is far wider than the usual joint a piece keeps its own border."""
    b = np.array([[*p.pts.min(0), *p.pts.max(0)] for p in ps], float)
    out = b.copy()
    for ax, around in ((0, wrap in ("both", "x")), (1, wrap in ("both", "y"))):
        lo, hi, a0, a1 = b[:, ax], b[:, ax + 2], b[:, 1 - ax], b[:, 3 - ax]
        turns = [k * S for k in (-1, 0, 1)] if wrap in (("both", "y") if ax == 0 else ("both", "x")) else [0]
        beside = sum((np.minimum(a1[:, None], a1[None] + k) - np.maximum(a0[:, None], a0[None] + k)).clip(0) for k in turns) > 0.3 * np.minimum((a1 - a0)[:, None], (a1 - a0)[None])
        gap = lo[None] - hi[:, None]                                           # from piece i to the piece j behind it
        gap = np.where(gap < -1, gap + S, gap) if around else np.where(gap < -1, np.inf, gap)
        gap = np.where(beside, gap, np.inf)
        after, before = gap.min(1), gap.min(0)
        seen = np.isfinite(after)
        most = 3 * np.median(after[seen]) + 1 if seen.any() else 0
        out[:, ax + 2] += np.where(after <= most, after / 2, 0)
        out[:, ax] -= np.where(before <= most, before / 2, 0)
    return out


def recipe_text(m: Measured, command: str = "") -> str:
    k = m.units / S
    f = lambda v: f"{v * k + 0.0:.1f}".rstrip("0").rstrip(".")
    xy = lambda p: " ".join(f"{f(x)} {f(y)}" for x, y in p)
    out = [f"# Measured from {m.name} ({m.size[0]} x {m.size[1]} pixels) by patina measure{' ' + command if command else ''}",
           "# Take it over in a recipe of the same folder with: use(\"THIS FILE\"). Places are in pixels of the original (units).", ""]
    for name, (t, colour, bright, note) in m.tables.items():
        kind = ', kind="brightness"' if bright else ""
        out += [f"# {note}", f'{name} = by_place(wrap="{m.wrap}"{kind}, values="""', hex_rows(t, colour), '""")' + (".color" if colour else ""), ""]
    out += ["# its colours from dark to light, each piece of id= its own mix: loose things, stones, bricks",
            "def m_palette(id, size=0.05, seed=1):",
            "    return palette(id=id, colors=[" + ", ".join(f'({a:g}, "{c}")' for a, c in m.steps) + "], size=size, pieces=0.75, seed=seed)", "",
            "# the same range by a number: 0 = its darkest colour, 1 = its lightest",
            "def m_range(x):", "    return ramp(x, [" + ", ".join(f'({a:g}, "{c}")' for a, c in m.steps) + "])", "",
            f"m_units = {m.units}                      # the width of the original in pixels: the unit of all places here", "",
            f"m_turns = {m.turns}                         # rotate90(x, turns=m_turns) turns a finished map the way the original stands", "",
            f"m_mean = {float(linear(m.tables['m_tone'][0]).mean()):.4f}                    # the average of m_tone: m_tone / m_mean is 1 where it is as bright as on average",
            f"m_clean = {float(np.percentile(linear(m.tables['m_tone'][0]), 80)):.4f}                   # brightness of the clean places: 1 - m_tone / m_clean is how much darker it is there (stains, dirt), 0..1", ""]
    if m.wants_marks:
        out += [f'm_mark_color = "{hex_of(stored(m.mark))}"', ""] if m.mark is not None else [
            "# no painted lines or letters were found", 'm_mark = by_place(values="""', "00", "00", '""")', 'm_mark_color = "#c8c8c0"', ""]
    if m.pieces:
        out += [f"m_piece_size = {np.median([min(np.minimum(np.ptp(p.pts, axis=0), S)) for p in m.pieces]) / S:.4f}               # how high (or wide, the smaller of the two) a usual piece is, a fraction of the picture", ""]
        out += [f"# {len(m.pieces)} pieces: m_pieces.mask, .id (each its own), .edge, .uv, .color (c= of each piece); height 1 on a piece, 0 between them",
                f'm_pieces = layout(units={m.units}, wrap="{m.wrap}", edge=0, parts="""', *(f"poly {xy(p.pts)} h=1 c={c}" for p, c in zip(m.pieces, m.piece_color)), '""")', ""]
        if m.wall:
            c, rgb = m.wall, lambda v: "rgb(" + ", ".join(f"{x:.3f}" for x in v) + ")"
            out += [f"m_course = {m.course:.5f}                 # height of a course, brick and joint, a fraction of the picture: size= of bricks()", "",
                    "# how the colour wanders, as factors: clay * mix(m_patch[0], m_patch[1], b.mottle), the same with m_tint and clouds of your own, m_grain and b.speck; m_sand is for the mortar",
                    *(f"m_{n} = [{rgb(lo)}, {rgb(hi)}]" for n, (lo, hi) in (("patch", c.patch), ("tint", c.tint), ("grain", c.grain), ("sand", c.sand))), "",
                    f"m_burnt = {rgb(c.burnt)}   # colour of the dark spots on the bricks", f"m_burnt_share = {c.burnt_share:.4f}             # how much of the bricks they cover",
                    f"m_smeared = {c.smeared:.3f}                  # how much of the bricks looks like mortar", ""]
        if all(len(p.pts) == 4 for p in m.pieces):                             # rows of boxes: also as numbers
            rgb = lambda c: ", ".join(str(int(c[i:i + 2], 16)) for i in (1, 3, 5))
            row = lambda b: ", ".join(f(v) for v in b)
            out += [f"# the same pieces as numbers, for a @pixel function with units={m.units}: left, top, right, bottom, and red, green, blue (0 to 255). Piece i has the id i + 1",
                    "m_boxes = [" + ",\n    ".join(f"({row((*p.pts.min(0), *p.pts.max(0)))}, {rgb(c)})" for p, c in zip(m.pieces, m.piece_color)) + "]", "",
                    "# and with the joints shared out, so that they touch each other: left, top, right, bottom",
                    "m_cells = [" + ",\n    ".join(f"({row(b)})" for b in cells_of(m.pieces, m.wrap)) + "]", ""]
    if m.level is not None:
        out += [f"# {len(m.level)} thin dark lines run level across the whole picture: their heights, 0 = top", "m_level_at = [" + ", ".join(f"{y:.4f}" for y in m.level) + "]", ""]
    if m.spots or m.wants_spots:
        out += [f"# {len(m.spots)} round spots, the clearest first", f'm_spots = layout(units={m.units}, wrap="{m.wrap}", edge=0, parts="""',
                "\n".join(f"disc {f(x)} {f(y)} r={f(max(r, 0.6))} h=1" for x, y, r, _ in m.spots) or "disc 0 0 r=0.6 h=0", '""")', ""]
    if m.wants_spots:
        out += ["# the same places as a list, fractions of the picture: ties= of cast_concrete, stamps, points",
                "m_spot_at = [" + ", ".join(f"({x / S:.4f}, {y / S:.4f})" for x, y, *_ in m.spots[:64]) + "]", f"m_spot_size = {2 * np.median([r for *_, r, _ in m.spots]) / S if m.spots else 0:.4f}               # across, a fraction of the picture", ""]
    if m.lines or m.wants_lines:
        top = max((w for _, w in m.lines), default=1.0)
        out += [f"# {len(m.lines)} lines, the clearest and longest first: their middle, h = how wide each one is, 1 = m_line_width (a fraction of the picture)",
                "# they open with crack_open(m_lines.height, width=m_line_width); scratches and seams: crumb=0, web=0", f"m_line_width = {top / S:.5f}", f'm_lines = layout(units={m.units}, wrap="{m.wrap}", edge=0, parts="""',
                "\n".join(f"{'curve' if len(p) > 2 else 'bar'} {xy(p)} w=0.2 h={max(w / top, 0.05):.2f}" for p, w in m.lines) or "bar 0 0 1 0 w=0.2 h=0", '""")', ""]
    return "\n".join(out)


def report(m: Measured, file: str) -> str:
    out = [f"{m.name}: {m.size[0]} x {m.size[1]} pixels, average colour {hex_of(stored(np.array(m.mean)))}. Tables of {m.cells} x {m.cells} cells, written to {file}",
           f"In the recipe: use(\"{Path(file).name}\"), then:"]
    way = {"x": "y", "y": "x"}.get(m.wrap, m.wrap) if m.turns else m.wrap
    if way != "both":
        out.insert(1, {"x": 'It repeats sideways only, its top and bottom do not fit together: material(..., tile="x"). ', "y": "It repeats up and down only, left and right do not fit "
                       "together. ", "none": 'Its borders do not fit together, it is one picture and no tile: material(..., tile="none"). '}[way] + "Not so? --wrap both")
    out += ["  m_color     colour of each area (times 0.5 + fine_detail(...).tone it is an albedo with the right colours at the right places)",
            "  m_tone      brightness of each area, dark spots left out;  m_busy  where the fine contrast is strong",
            "  main colours and the table that says where each one is:"]
    out.insert(-1, "  m_mean      average of m_tone: m_tone / m_mean makes places lighter and darker as in the original")
    out.insert(-1, "  m_range(x)  the same colours by a number, 0 = darkest, 1 = lightest: m_range(tile_random(id=x.id).value)")
    out.insert(-3, "  m_palette(id=, size=, seed=)  colours of single pieces, spread from dark to light as in the original: " + " ".join(c for _, c in m.steps))
    out += [f"    {c['name']}  {c['hex']}  {c['share_pct']:4.0f} %  {c['where']}" for c in m.colours]
    out += [f"  {n:11s} {t[3]}" for n, t in m.tables.items() if n not in ("m_color", "m_tone", "m_busy") and not re.fullmatch(r"m_c\d+", n)]
    if m.pieces:
        a = [np.minimum(np.ptp(p.pts, axis=0), S) * m.units / S for p in m.pieces]
        g = sum(p.guess for p in m.pieces)
        out.append(f"  m_pieces    {len(m.pieces)} pieces, middle size {np.median([v[0] for v in a]):.0f} x {np.median([v[1] for v in a]):.0f} pixels"
                   + (f"; {g} of them beside a joint that is not visible in the original and was guessed from the usual length" if g else "")
                   + ". Outputs mask, id, edge, uv, color (the colour of each piece)")
        if all(len(p.pts) == 4 for p in m.pieces):
            out.append("  m_boxes, m_cells   the same as tables of numbers for your own @pixel function: corners and colour of each piece, and the corners when the joints are shared out")
    if m.spots:
        out.append(f"  m_spots     {len(m.spots)} round spots, radius {min(r for *_, r, _ in m.spots) * m.units / S:.1f} to {max(r for *_, r, _ in m.spots) * m.units / S:.1f} pixels, the clearest first; the numbers in the picture are the lines of the table: delete what is no spot, or give --area")
    if m.level is not None:
        out.append(f"  m_level_at  {len(m.level)} level joints across the whole picture, heights " + (", ".join(f"{y:.3f}" for y in m.level) or "(none found)"))
    if m.lines:
        out.append(f"  m_lines     {len(m.lines)} lines, the widest m_line_width = {max(w for _, w in m.lines) / S:.4f} of the picture: crack_open(m_lines.height, width=m_line_width)")
    return "\n".join(out + [f"  note: {n}" for n in m.notes])


def picture(m: Measured, box: int = 640) -> Image.Image:
    """the original with everything that was found drawn on it, and the tables beside it"""
    big = Image.fromarray((m.rgb * 255 + 0.5).astype(np.uint8)).resize((2 * box, 2 * box), Image.Resampling.BICUBIC)
    g, k = ImageDraw.Draw(big), 2 * box / S
    rng = np.random.default_rng(4)
    for i, p in enumerate(m.pieces, 1):
        c = tuple(int(v) for v in rng.integers(110, 256, 3))
        for sx in ((-S, 0, S) if m.wrap in ("x", "both") else (0,)):
            for sy in ((-S, 0, S) if m.wrap in ("y", "both") else (0,)):
                q = [((x + sx) * k, (y + sy) * k) for x, y in p.pts]
                if max(x for x, _ in q) > 0 and min(x for x, _ in q) < 2 * box and max(y for _, y in q) > 0 and min(y for _, y in q) < 2 * box:
                    g.line(q + q[:1], fill=(255, 60, 60) if p.guess else c, width=2)
        x, y = (p.pts.mean(0) % S) * k
        g.text((x - 6, y - 5), str(i), fill=(255, 255, 0))
    for i, (x, y, r, _) in enumerate(m.spots, 1):
        g.ellipse([(x - r) * k, (y - r) * k, (x + r) * k, (y + r) * k], outline=(0, 255, 255), width=2)
        g.text(((x + r) * k + 2, (y - r) * k - 6), str(i), fill=(0, 255, 255))
    for p, _ in m.lines:
        g.line([tuple(v * k) for v in p], fill=(255, 80, 255), width=2)
    first = ("m_color", "m_skin", "m_lost", "m_under", "m_piece_color", "m_joint_color", "m_tone", "m_busy")
    names = [n for n in first if n in m.tables] + [n for n in m.tables if n not in first]
    side, cols = box // 2, max(2, math.ceil(len(names) / 4))
    out = Image.new("RGB", (2 * box + 12 + cols * (side + 8), 2 * box), (24, 24, 26))
    out.paste(big, (0, 0))
    d = ImageDraw.Draw(out)
    for i, n in enumerate(names[:4 * cols]):
        t = m.tables[n][0]
        a = (np.clip(t, 0, 1) * 255 + 0.5).astype(np.uint8)
        x, y = 2 * box + 12 + (i // 4) * (side + 8), (i % 4) * side
        out.paste(Image.fromarray(a if a.ndim == 3 else np.repeat(a[..., None], 3, 2)).resize((side, side - 18), Image.Resampling.NEAREST), (x, y + 18))
        d.text((x + 2, y + 3), n + ("  " + m.tables[n][3][9:16] if re.fullmatch(r"m_c\d+", n) else ""), fill=(255, 255, 255))
    return out
