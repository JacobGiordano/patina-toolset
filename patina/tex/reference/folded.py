"""numpy reference for folded (patina/tex/wgsl/pattern/folded.wgsl): a sheet that was folded up and spread out again.

1. ``unfold`` (host, shared with the node) lays the creases. The first folds run right across the tile, ridge and furrow in turn. The later
   ones were folded through all layers at once, so in every strip between two first folds they turn over (a ridge becomes a furrow, the
   rule of every folded map) and sit a little to the side. Then the sheet settles under them with some slack (``sheet.settle``): panels
   tilt and folds run from crossing to crossing. It was handled as well: creases along the borders of random patches of several sizes
   (``crumples``) belong to its shape at rest; where they meet the cloth stands up in points, with flat faces between them. Its own weight
   presses the wide waves flat.
2. The shader reads that shape as a smooth surface from a grid (cubic spline) and sharpens the crease lines, which are finer than the
   grid: it takes from the host how far the sheet bends at every place of a crease and adds the tip the grid rounds off. crease: the
   lines themselves, some worn, some hardly, and the ridges of the crumples.

Lengths are fractions of the tile, so the sheet is the same at every render size.
"""

from __future__ import annotations

import functools

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise, smooth
from patina.tex.reference.sheet import Dice, clouds, read, settle, spline, weights

F32, U32 = np.float32, np.uint32
KNOTS = 16                             # places along a crease where its offset and its bend are given
HEAD, COLS = 4, 4 + 2 * 16              # of a crease: where, where it ends, wear, - | offsets | tips
BLUR = 1.2 * 2 ** 0.5                   # how wide the grid draws a crease, grid cells
THICK = 0.004                           # of the sheet, of a panel, at stiff 0.5: sets how sharply it can bend
WIDE = 0.35                             # the billows it falls into by itself, of a panel, at stiff 0; its weight presses wider ones flat
UNIT = 0.2                              # of a panel: height 0 to 1
LINE = 0.0045                           # half width of the worn line, of a panel
PATCHES = ((1.6, 1.0), (3.7, 0.8), (8.0, 0.55), (17.0, 0.18))      # of the crumples: per panel, how sharp


def grid(count) -> int:
    return 512


def panel(count) -> float:
    return float((count[0] * count[1]) ** -0.5)


def knots(values, t, wrap):
    """The smooth line through about KNOTS values along t (0..1), values[..., KNOTS]; wrap: it goes on over the border."""
    x = (t * F32(KNOTS) - F32(0.5)).astype(F32)
    i = np.floor(x)
    out = 0
    for q, a in enumerate(weights((x - i).astype(F32))):
        k = i.astype(np.int64) + q - 1
        out = out + a * values[k % KNOTS if wrap else np.clip(k, 0, KNOTS - 1)]
    return out.astype(F32)


def _lines(d, n):
    """Curvature of a crease of angle 1 on the grid, at distance d from it (tile widths)."""
    return (np.exp(-(d * n / 1.2) ** 2) * n / 1.2 / np.sqrt(np.pi)).astype(F32)


def crumples(key, n: int, cells: int):
    """What handling leaves: creases along the borders of cells x cells random patches, as curvature (xx, xy, yy). They meet in points, as the
    creases of crumpled paper do; a few are sharp, most hardly there."""
    c = ((np.arange(n) + 0.5) / n * cells).astype(F32)
    X, Y = np.meshgrid(c, c)
    ix, iy = np.floor(X).astype(np.int64), np.floor(Y).astype(np.int64)
    P = []
    for b in range(-2, 3):
        for a in range(-2, 3):
            i, j = (ix + a) % cells, (iy + b) % cells
            k = rng.hash2(U32(key), i.astype(U32), j.astype(U32))
            P.append((ix + a + F32(0.05) + F32(0.9) * rng.u01(k), iy + b + F32(0.05) + F32(0.9) * rng.u01(rng.hash2(k, U32(1), U32(0))), i + j * cells))
    px, py, name = (np.stack(v) for v in zip(*P))
    d = (px - X) ** 2 + (py - Y) ** 2
    near = np.argpartition(d, (0, 1, 2), axis=0)[:3]
    get = lambda a, q: np.take_along_axis(a, near[q: q + 1], 0)[0]                                        # noqa: E731
    out = [np.zeros((n, n), F32) for _ in range(3)]
    for q in (1, 2):
        x, y = get(px, q) - get(px, 0), get(py, q) - get(py, 0)
        far = np.maximum(np.hypot(x, y), 1e-6)
        x, y = x / far, y / far
        lo, hi = np.minimum(get(name, 0), get(name, q)), np.maximum(get(name, 0), get(name, q))
        h = rng.hash2(rng.hash_seed(U32(key), U32(77)), lo.astype(U32), hi.astype(U32))
        angle = rng.u01(h).astype(F32) ** 3 * np.where(rng.u01(rng.hash2(h, U32(3), U32(0))) < 0.5, -1, 1)
        line = angle * _lines((get(d, q) - get(d, 0)) / (2 * far) / cells, n)
        for t, f in zip(out, (x * x, x * y, y * y)):
            t += (line * f).astype(F32)
    return out


@functools.lru_cache(maxsize=16)
def unfold(seed: int, count: tuple, fold: float, rumple: float, crumple: float, stiff: float, uneven: float):
    """The table of the shader: heights (n x n spline coefficients, tile widths), sharp ridges (n x n), the first folds (rows x COLS), the
    later folds (rows x columns x 2 x COLS)."""
    u, n, P = Dice(seed), grid(count), panel(count)
    C, R = count
    angle = 2.0 * fold
    field = lambda k, f: clouds(rng.hash_seed(U32(seed), U32(900 + k)), n, f / P)                            # noqa: E731
    calm = lambda a: 0.25 * np.roll(a, 1) + 0.5 * a + 0.25 * np.roll(a, -1)                                # noqa: E731
    knot = lambda: 0.02 * uneven * P * calm(calm(u(KNOTS) - 0.5))                                          # noqa: E731  a fold is all but straight
    ys = (np.arange(R) + 0.5 + 0.7 * uneven * (u(R) - 0.5)) / R
    rows = np.zeros((R, COLS))
    rows[:, 0] = ys
    first = np.where(np.arange(R) % 2 == 0, 1, -1) * np.where(u(R) < 0.3 * uneven, -1, 1) * (1 - uneven + 1.1 * uneven * u(R) ** 1.5)
    later = np.zeros((R, 2 * C, COLS))
    bend = np.zeros((R, 2 * C))
    xs = (np.arange(C) + 0.5 + 0.7 * uneven * (u(C) - 0.5)) / C
    through = u(C) < 0.4                                                                                    # folded before the strips: in line in all of them
    worn = lambda bend: max(bend, -0.2 * bend) * (0.2 + 0.8 * u()) * min(5 * fold, 1)                       # noqa: E731  a ridge is rubbed, a furrow hardly
    for j in range(R):
        rows[j, 2] = worn(first[j])
        rows[j, HEAD: HEAD + KNOTS] = knot()
        for i in range(C):
            there, aside, lean = u() > 0.7 * uneven * (1 - 0.6 * through[i]), u(), u() - 0.5
            x = xs[i] + (0 if through[i] else (0.9 * uneven if aside * 3 % 1 < 0.5 else 0.06) * (aside - 0.5)) / C
            bend[j, i] = there * (-1) ** (i + j) * (1 - uneven + 1.2 * uneven * u() ** 1.5)
            later[j, i, :3] = x, x + (0 if through[i] else 0.05 * lean / C), worn(bend[j, i])
            later[j, i, HEAD: HEAD + KNOTS] = knot()
            if u() < 0.45 * uneven:                                                                       # folded there twice, or another day
                x = x + (0.08 + 0.35 * u()) / C
                bend[j, C + i] = 0.8 * (u() - 0.5)
                later[j, C + i, :3] = x, x + 0.05 * (u() - 0.5) / C, worn(bend[j, C + i])
                later[j, C + i, HEAD: HEAD + KNOTS] = knot()
    c = ((np.arange(n) + 0.5) / n).astype(F32)
    X, Y = np.meshgrid(c, c)
    rest = [np.zeros((n, n), F32) for _ in range(3)]
    fade = [np.clip(1 + 1.2 * uneven * field(k, 0.8), 0, 3) for k in (10, 11)]                               # here pressed out, there still sharp
    for j in range(R):
        rest[2] += F32(-angle * first[j]) * _lines(_across(rows[j], X, Y, True), n) * fade[0]
        y0, y1 = ys[j], ys[(j + 1) % R] + (j == R - 1)
        for i in np.nonzero(bend[j])[0]:
            t = _along(Y, y0, y1)
            rest[0] += F32(-angle * bend[j, i]) * _lines(_across(later[j, i], X, t, False), n) * (t < 1) * fade[1]
    if crumple > 0:
        much = np.clip(0.55 + 0.45 * field(5, 1.0), 0.05, 2)
        for k, (cells, sharp) in enumerate(PATCHES):
            cells = max(int(round(cells / P)), 3)
            if cells <= n // 4:
                for a, b in zip(rest, crumples(rng.hash_seed(U32(seed), U32(920 + k)), n, cells)):
                    a += F32(2.4 * crumple * sharp) * b * much
    slack = 0.02 * rumple * rumple
    loose = [np.exp(0.9 * field(k, 0.6) - 0.4) for k in (0, 1)]                                              # pulled flat here, bunched there
    thick, wide = THICK * P * 2 ** (3 * stiff - 1.5), P * (WIDE + 0.3 * stiff)
    w = settle(rest, [slack * loose[0], np.zeros((n, n), F32), slack * loose[1]], 0.003 * P * field(4, 2.2), thick,
               thick * thick / 12 * (2 * np.pi / wide) ** 4, pace=12000 * P * P, steps=(300, 200, 100, 60))
    coef = spline(w)
    gx, gy = np.roll(w, -1, 1) - 2 * w + np.roll(w, 1, 1), np.roll(w, -1, 0) - 2 * w + np.roll(w, 1, 0)
    worn = spline(np.clip((-(gx + gy) * n * n * P - 4) / 16, 0, 1))                                           # the ridges, where a hand rubs
    # the tip the grid cuts off a crease: from how far it bends there (three cells to either side)
    t, h, b = ((np.arange(KNOTS) + 0.5) / KNOTS).astype(F32), 1 / n, BLUR / n

    def tips(x, y, dx, dy):
        a = read(coef, x + dx * F32(3 * h), y + dy * F32(3 * h)) + read(coef, x - dx * F32(3 * h), y - dy * F32(3 * h)) - F32(2) * read(coef, x, y)
        return -a / (3 * h - 0.5642 * b) / 2 * b * 0.5642

    for j in range(R):
        rows[j, HEAD + KNOTS:] = tips(t, (ys[j] + rows[j, HEAD: HEAD + KNOTS]).astype(F32), F32(0), F32(1)) * (first[j] != 0)
        y0, y1 = ys[j], ys[(j + 1) % R] + (j == R - 1)
        for i in np.nonzero(bend[j])[0]:
            q = later[j, i]
            q[HEAD + KNOTS:] = tips((q[0] + (q[1] - q[0]) * t + q[HEAD: HEAD + KNOTS]).astype(F32), (y0 + (y1 - y0) * t).astype(F32), F32(1), F32(0))
    table = np.concatenate([coef.ravel(), worn.ravel(), rows.ravel(), later.ravel()]).astype(F32)
    table.setflags(write=False)
    return table


def _across(q, X, Y, first):
    """Distance from a crease, straight across it: a first fold (Y is the tile's) or a later one (Y runs 0..1 along it)."""
    q = q.astype(F32)
    d = (Y - q[0] - knots(q[HEAD: HEAD + KNOTS], X, True)) if first else (X - q[0] - (q[1] - q[0]) * Y - knots(q[HEAD: HEAD + KNOTS], Y, False))
    return (d - np.floor(d + F32(0.5))).astype(F32)


def _along(Y, y0, y1):
    """0..1 between two first folds, 1 and more outside."""
    d = (Y - F32(y0)).astype(F32)
    return ((d - np.floor(d)) / F32(y1 - y0)).astype(F32)


def unfolded(ctx, p):
    r = lambda n: round(float(p[n]), 7)                                                                        # noqa: E731
    return unfold(int(rng.hash_seed(ctx.seed, p["seed"])), (int(p["count"][0]), int(p["count"][1])), r("fold"), r("rumple"), r("crumple"), r("stiff"), r("uneven"))


def folded(ctx, inputs, p):
    w, h = ctx.size
    count = (int(p["count"][0]), int(p["count"][1]))
    C, R = count
    table, n, P, W = unfolded(ctx, p), grid(count), panel(count), F32(w)
    coef, worn = table[: n * n].reshape(n, n), table[n * n: 2 * n * n].reshape(n, n)
    rows = table[2 * n * n: 2 * n * n + R * COLS].reshape(R, COLS)
    later = table[2 * n * n + R * COLS:].reshape(R, 2 * C, COLS)
    U, V = np.meshgrid(((np.arange(w, dtype=F32) + F32(0.5)) / F32(w)).astype(F32), ((np.arange(h, dtype=F32) + F32(0.5)) / F32(h)).astype(F32))
    z, blur = read(coef, U, V), F32(BLUR / n)
    line = np.zeros((h, w), F32)
    true = F32(LINE * P)
    wide = max(true, F32(0.6) / W)

    def crease(d, q, t, wrap, inside, ends, z, line):
        x = np.maximum(F32(1) - np.abs(d) / (F32(2.2) * blur), F32(0))
        z = z + knots(q[HEAD + KNOTS:], t, wrap) * inside * ends * (x * x) * (x * x)
        e = d / wide
        return z, np.maximum(line, q[2] * inside * (true / wide) * np.exp(-e * e))

    one = np.ones((h, w), F32)
    for j in range(R):
        z, line = crease(_across(rows[j], U, V, True), rows[j], U, True, one, one, z, line)
        to = rows[(j + 1) % R, 0] + F32(j == R - 1)
        t = _along(V, rows[j, 0], to)
        ends = smooth(0.0, F32(3) * blur, np.minimum(t, one - t) * (to - rows[j, 0]))                     # where it meets the first folds its tip runs out
        for i in range(2 * C):
            if later[j, i, 2] > 0:                                                                       # 0: no such fold
                z, line = crease(_across(later[j, i], U, t, False), later[j, i], t, False, (t < F32(1)).astype(F32), ends, z, line)
    # the rub breaks up: it takes the high threads first
    s = rng.hash_seed(ctx.seed, p["seed"])
    rub = np.clip(F32(0.85) + F32(2.2) * noise(rng.hash_seed(s, U32(950)), U, V, max(int(3 / P), 1), W, 9, 0.8), 0, 1)
    crease_ = np.clip(np.maximum(line, read(worn, U, V)) * rub, 0, 1)
    return {"height": np.clip(F32(0.5) + z / F32(UNIT * P), 0, 1).astype(F32), "crease": crease_.astype(F32)}
