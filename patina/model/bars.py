"""Gratings and frames of steel bars, built like the real things: rolled profiles, rivets, welds, expanded sheet. Centimetres inside."""

from __future__ import annotations

import numpy as np

from patina.model.fabric import grime
from patina.model.looks import look
from patina.model.registry import builder, num, switch
from patina.model.solid import Solid, bend, noise, unit

SC = 46.0                                                # centimetres of steel on one picture
mm = lambda v: v / 460.0  # noqa: E731                     a place down the picture, given in millimetres
Z, X = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])

look("grating_steel", "rolled steel bars that were walked on for a long time", (0.46, 0.46),
     "across: along the bar; down in millimetres: 0 to 60 the top of wide bars, to 132 their edges and underside, 140 to 300 upright webs (upper edge at 140), 300 to 400 the top of "
     "narrow bars (300 to 330) and their edges, from 400 rivet heads as discs, one every 46 mm")
look("painted_tube", "steel tubes and flat bars under an old coat of grey paint", (0.46, 0.46),
     "across: along the tube; down in millimetres: 0 to 146 wide faces, to 226 and to 306 narrower ones, to 380 flat bars, from 380 bolt heads as discs, one every 46 mm")
look("painted_mesh", "strands of expanded steel under an old coat of grey paint", (0.46, 0.46),
     "across: along a strand, a knuckle at every 1/strands; down: from nearly sound to rusted through")

T_BAR = np.array([(-2.97, -0.1), (-2.87, 0), (2.87, 0), (2.97, -0.1), (2.97, -0.6), (0.29, -0.6), (-0.29, -0.6), (-2.97, -0.6)])      # 60 mm wide, 6 mm thick; its web is a bar of its own
T_FACES = [mm(v) for v in (0, 1, 59, 61, 66, 95, 100, 126)]


def _tread(seed):
    n = noise(seed + 3, 7, 43, 129)
    return lambda P, N: np.clip(np.array([0.97, 0.96, 0.95]) + 0.035 * n(P[:, 0], P[:, 1])[:, None] * np.array([1, 0.95, 0.85]), 0.8, 1)


def _rivet(m, c, up, rng, r=0.92, h=0.43, low=False, sides=10):
    k = rng.integers(10)
    p = [(0, r), (0.45 * h, 0.9 * r), (0.85 * h, 0.55 * r), (h, 0.003)] if not low else [(0, r), (h, 0.55 * r), (h * 1.02, 0.003)]
    m.lathe(c - up * 0.09, up, np.array([np.cos(k), np.sin(k), 0.0]), p, sides if not low else max(5, sides - 3), (k + 0.5) / 10, mm(430), (SC, 0.1), 60, disc=True)


def _weld(m, a, b, up, rng, radius):
    m.bead(a, b, up, rng, radius, SC, mm(150 + rng.uniform(0, 90)), mm(20))


@builder("bar_grating", group="gratings", doc="""Walkway grating: upright flat bars with twisted square rods pressed and welded into them, a band all round. The bars run along y,
         its top is what one walks on. Lay it on beams with .at(0, 0, z).""",
         settings=dict(
             width=num(1.0, 0.2, 6.0, "m", "across the bars (x)"),
             length=num(1.0, 0.2, 6.0, "m", "along the bars (y)"),
             bar=num(30, 10, 80, "mm", "height of the bars"),
             thickness=num(4, 2, 10, "mm", "of the bars"),
             gap=num(30, 12, 80, "mm", "between two bars"),
             rods=num(100, 25, 300, "mm", "from one twisted rod to the next"),
             trodden=num(0.4, 0.0, 6.0, "cm", "how far it has sunk in the middle"),
             bent=num(0.1, 0.0, 1.0, "share", "of the bars that something has knocked out of line"),
         ), example='bar_grating(width=1, length=2).at(0, 0, 0.5)')
def bar_grating(width, length, bar, thickness, gap, rods, trodden, bent, seed, detail):
    W, L, h, t, g = width * 100, length * 100, bar / 10, thickness / 10, gap / 10
    rng, m = np.random.default_rng(seed + 11), Solid("grating_steel", "grating", _tread(seed))
    n = max(2, int(round((W - t) / (g + t))) + 1)
    k = max(1, int(round(L / (rods / 10))))
    xs, ys = np.linspace(-W / 2 + t / 2, W / 2 - t / 2, n), (np.arange(k) + 0.5) / k * L - L / 2
    slow, uneven = noise(seed + 8, 7, 57, 200), 0.12 * min(1, trodden)
    sink = lambda x, y: -trodden * np.clip(1 - (2 * x / W) ** 2, 0, 1) * np.clip(1 - (2 * y / L) ** 4, 0, 1) + uneven * slow(x, y) * np.clip((L / 2 - np.abs(y)) / 20, 0, 1)  # noqa: E731
    steps = max(2, int(round(L / 25 * min(2, detail)))) if trodden > 0.05 else 1
    b = min(0.06, 0.2 * t)
    ring = [(-t / 2, -b), (-t / 2 + b, 0), (t / 2 - b, 0), (t / 2, -b), (t / 2, -h), (-t / 2, -h)]
    side = mm(142) if h < 15 else mm(140)
    np.zeros((n, k))
    for i, x in enumerate(xs):
        knock = 0 < i < n - 1 and rng.random() < bent
        between = np.concatenate([np.linspace(a, c, max(1, int(round((c - a) / (L / steps)))) + 1)[:-1] for a, c in zip(np.r_[-L / 2, ys], np.r_[ys, L / 2])] + [[L / 2]])
        dx = np.zeros(len(between))
        if knock:                                        # held by the rods, bowed between two of them
            j = int(rng.integers(0, k + 1))
            lo, hi = np.r_[-L / 2, ys][j], np.r_[ys, L / 2][j]
            between = np.unique(np.r_[between, np.linspace(lo, hi, 7)])
            dx = rng.choice([-1, 1]) * rng.uniform(0.12, 0.3) * g * np.sin(np.pi * np.clip((between - lo) / max(hi - lo, 1e-6), 0, 1)) ** 2
        C = np.stack([x + dx, between, h + sink(x, between)], 1)
        m.bar(C, Z, ring, [mm(300), mm(301), mm(330), side, mm(310), side], rng.uniform(0, 1), SC, cut=(rng.uniform(0, 1), mm(200)))
    r = min(0.3, 0.45 * t + 0.1)
    turns = max(6, int(round(W / 2.2 * min(1.5, detail))))
    for j, y in enumerate(ys):                           # the rods: square, twisted, their tops level with the bars
        px = np.linspace(-W / 2 + t, W / 2 - t, turns)
        C = np.stack([px, np.full(turns, y) + 0.03 * slow(px + 77, y), h - r * 0.92 + sink(px, y)], 1)
        m.tube(C, Z, r * 1.25, (px + W / 2) / SC + rng.uniform(0, 1), mm(315), mm(12), 4, (0, 0), twist=px * 2 * np.pi / 8.5 + rng.uniform(0, 6))
        for i, x in enumerate(xs[1:-1]):                 # the steel pushed up beside the rod where it was pressed in
            c = np.array([x + rng.normal(0, 0.02), y + rng.normal(0, 0.05), h + sink(x, y)])
            _rivet(m, c, Z, rng, 0.5 * t + rng.uniform(0.16, 0.26), 0.09 + rng.uniform(0.04, 0.09), True, max(6, int(9 * min(1, detail))))
    e = 0.02
    band = [(-t / 2, -b), (-t / 2 + b, 0), (t / 2 - b, 0), (t / 2, -b), (t / 2, -h), (-t / 2, -h)]
    for s in (-1, 1):                                    # the band at both ends, a short weld to every second bar
        y = s * (L / 2 + t / 2 - e)
        m.bar([[-W / 2, y, h - 0.02], [W / 2, y, h - 0.02]], Z, band, [mm(300), mm(301), mm(330), side, mm(310), side], rng.uniform(0, 1), SC, cut=(0.4, mm(200)))
        for i in range(0, n, 2):
            q = s * (L / 2 - 0.1)
            _weld(m, np.array([xs[i] + t / 2, q, h - 0.3]), np.array([xs[i] + t / 2, q, h - min(0.8 * h, 1.9)]), X, rng, 0.17)
    return [m.piece(0.01)]


@builder("riveted_grating", group="gratings", doc="""An old riveted walkway grating: wide T bars along y, between them pairs of bent angle bars that meet back to back and make hexagons, rivets
         through both. Heavier and older than bar_grating.""",
         settings=dict(
             width=num(1.8, 0.3, 6.0, "m", "across the bars (x)"),
             length=num(1.8, 0.3, 6.0, "m", "along the bars (y)"),
             cell=num(35, 18, 60, "cm", "from one T bar to the next, about; it is fitted to the width"),
             trodden=num(0.5, 0.0, 6.0, "cm", "how far it has sunk in the middle"),
         ), example='riveted_grating(width=1.8, length=1.8).at(0, 0, 0.5)')
def riveted_grating(width, length, cell, trodden, seed, detail):
    W, L = width * 100, length * 100
    rng, m = np.random.default_rng(seed + 4), Solid("grating_steel", "grating", _tread(seed))
    n, p = max(1, int(round((W - 6) / cell))), max(1, int(round(L / (1.73 * cell))))
    xs, per = np.linspace(-W / 2 + 2.97, W / 2 - 2.97, n + 1), L / p
    slow, top, low, sides = noise(seed + 8, 7, 57, 200), 4.0, 3.39, max(6, int(round(10 * min(1.5, detail))))
    sink = lambda x, y: -trodden * np.clip(1 - (2 * x / W) ** 2, 0, 1) * np.clip(1 - (2 * y / L) ** 4, 0, 1) + 0.07 * slow(x, y) * np.clip((L / 2 - np.abs(y)) / 20, 0, 1)  # noqa: E731
    ye = np.linspace(-L / 2, L / 2, max(3, int(round(L / 23)) + 1))
    for i, x in enumerate(xs):
        C = np.stack([x + 0.13 * np.sin(ye / 30 + 2 * i) * (np.abs(ye) < L / 2 - 4), ye, top + sink(x, ye)], 1)
        u = rng.uniform(0, 1)
        m.bar(C, Z, T_BAR, T_FACES, u, SC, cut=(u, mm(200)))
        m.bar(C * [1, 0.996, 1], Z, [(-0.29, -0.55), (0.29, -0.55), (0.29, -3.97), (-0.29, -3.97)], [mm(v) for v in (100, 142, 110, 142)], u + 0.3, SC, cut=(u + 0.3, mm(210)))
    a, w, t = 0.5, 2.46, 0.49                            # the angle: its web stands at 0, its flange lies towards its own T bar, under that one's flange
    faces = [mm(v) for v in (300, 301, 142, 335, 145, 310, 330)]
    for f in range(n):
        xm = (xs[f] + xs[f + 1]) / 2
        for sd in (1, -1):                               # from the left T bar, from the right one
            xb = xs[f] if sd > 0 else xs[f + 1]
            near, mid, path = xb + sd * 2.83, xm - sd * 0.03, []
            for q in range(p):
                y0 = -L / 2 + q * per
                path += [(y0 + per * v, k) for v, k in ((0.0, 0), (0.17, 0), (0.32, 1), (0.68, 1), (0.83, 0))]
            path = [*path, (L / 2, 0)]
            knock = rng.uniform(-0.17, 0.17, len(path)) * np.r_[0, 0, np.ones(len(path) - 4), 0, 0]
            C = np.array([[mid if k else near + sd * d * 0.3, np.clip(y, -L / 2 + 0.6, L / 2 - 0.6) + d * 1.5, low] for (y, k), d in zip(path, knock)])
            keep = np.r_[True, np.linalg.norm(np.diff(C, axis=0), axis=1) > 1]
            C, middle = C[keep], np.array([k for _, k in path])[keep]
            C[:, 2] += sink(C[:, 0], C[:, 1]) - np.where(middle, abs(rng.normal(0, 0.1)), 0)
            C = bend(C, min(2.9, 0.05 * per), max(3, int(round(4 * detail**0.5))))
            r = np.array([(-w, -0.07), (-w + 0.07, 0), (0, 0), (0, -2.93), (-a, -2.93), (-a, -t), (-w, -t)]) * [1 if sd > 0 else -1, 1]
            m.bar(C, Z, r, faces, rng.uniform(0, 1), SC, cut=(rng.uniform(0, 1), mm(200)))
            for q in range(p + 1):                       # rivets through both flanges, heads above and below
                for dy in (-0.17 * per + 2.4, 0.17 * per - 2.4):
                    y = -L / 2 + q * per + dy
                    if abs(y) > L / 2 - 1.5:
                        continue
                    x = xb + sd * 1.55
                    c = np.array([x + rng.normal(0, 0.09), y + rng.normal(0, 0.09), top + sink(x, y)])
                    _rivet(m, c, Z, rng, h=rng.uniform(0.29, 0.46), sides=sides)
                    _rivet(m, np.array([c[0], c[1], c[2] - top + low - t]), -Z, rng, 0.8, 0.37, True, sides)
        for q in range(p):                               # the two angles lie back to back, tacked together; now and then a flat bar is welded across
            y = -L / 2 + (q + 0.5) * per
            for dy in (-0.1 * per, 0.1 * per):
                _weld(m, np.array([xm, y + dy - 1.1, low - 0.05 + sink(xm, y)]), np.array([xm, y + dy + 1.1, low - 0.05 + sink(xm, y)]), Z, rng, 0.24)
            if q % 3 == p // 2 % 3:
                x0, x1 = xs[f] + 2.9, xs[f + 1] - 2.9
                C = np.stack([np.linspace(x0, x1, 4), np.full(4, y), top + sink(np.linspace(x0, x1, 4), y)], 1)
                m.bar(C, Z, [(-2.86, -0.1), (-2.76, 0), (2.76, 0), (2.86, -0.1), (2.86, -0.6), (-2.86, -0.6)], [mm(v) for v in (0, 1, 59, 61, 66, 126)], rng.uniform(0, 1), SC, cut=(0.3, mm(200)))
                for x in (x0, x1):
                    _weld(m, np.array([x, y - 2.8, top - 0.04 + sink(x, y)]), np.array([x, y + 2.8, top - 0.1 + sink(x, y)]), Z, rng, 0.27)
    for s in (-1, 1):
        m.bar([[-W / 2, s * (L / 2 - 0.3), low - 0.02], [W / 2, s * (L / 2 - 0.3), low - 0.02]], Z, [(-0.3, 0), (0.3, 0), (0.3, -3.34), (-0.3, -3.34)], [mm(v) for v in (310, 142, 330, 142)], 0.2, SC, cut=(0.4, mm(200)))
    return [m.piece(0.01)]


# ------------------------------------------------------------------ expanded metal in a frame

STRIPS = ((0, 146), (146, 226), (226, 306), (306, 380))                    # of painted_tube, millimetres


def _strip(width_cm: float, k: int) -> tuple[int, int]:
    return STRIPS[0] if width_cm > 8 else STRIPS[1 + k % 2]


def _tube(m, a, b, side, w, d, r, u, rings=2, caps=(True, True)):
    """A square tube from a to b: w across ``side``, d the other way, its corners rounded with radius r."""
    a, b, side = (np.asarray(q, float) for q in (a, b, side))
    t = unit(b - a)
    out, f = np.cross(t, side), np.linspace(0, 1, rings)
    C, long = a + (b - a) * f[:, None], np.linalg.norm(b - a)
    al, sg = np.radians([45, 22.5, 0, 0, 22.5, 45]), np.array([-1, -1, -1, 1, 1, 1])
    for k in range(4):                                   # each face with half of both corners beside it
        n, s = [out, side, -out, -side][k], [side, -out, -side, out][k]
        wide, deep = (w, d) if k % 2 == 0 else (d, w)
        h, z = wide / 2 - r, _strip(wide, k // 2)
        x, y = np.r_[-h - r * np.sin(al[:3]), h + r * np.sin(al[3:])], deep / 2 - r + r * np.cos(al)
        P = C[:, None] + s * x[None, :, None] + n * y[None, :, None]
        N = np.broadcast_to(n * np.cos(al)[None, :, None] + s * (np.sin(al) * sg)[None, :, None], P.shape)
        v = (z[0] + z[1]) / 2 + 10 * np.r_[-h - r * al[:3], h + r * al[3:]]
        uv = np.stack([np.broadcast_to((u + k * 0.31 + f * long / SC)[:, None], P.shape[:2]), np.broadcast_to(mm(v), P.shape[:2])], 2)
        i = (np.arange(rings - 1)[:, None] * 6 + np.arange(5)).ravel()
        T, Q = np.concatenate([np.stack([i, i + 1, i + 6], 1), np.stack([i + 1, i + 7, i + 6], 1)]), P.reshape(-1, 3)
        g = np.cross(Q[T[:, 1]] - Q[T[:, 0]], Q[T[:, 2]] - Q[T[:, 0]]).sum(0)
        m.put(Q, N.reshape(-1, 3), uv.reshape(-1, 2), T if g @ n > 0 else T[:, ::-1])
    for e, sg_ in ((0, -1), (1, 1)):
        if caps[e]:
            h, g = w / 2 - r * 0.3, d / 2 - r * 0.3
            p = [(-h, -g), (h, -g), (h, g), (-h, g)]
            Q, T = np.array([(a, b)[e] + side * i + out * j for i, j in p]), np.array([[0, 1, 2], [0, 2, 3]])
            up = np.cross(Q[1] - Q[0], Q[2] - Q[0]) @ t * sg_ > 0
            m.put(Q, np.tile(t * sg_, (4, 1)), np.array([[u + i / SC, mm(73) + j / SC] for i, j in p]), T if up else T[:, ::-1])


def _strands(m, fields, rng, wide, high, strand, thick, hit, torn, bow, rust, seed, over):
    """The sheet, slit and pulled open: every strand is a flat band that stands aslant, two of them grow together at every knuckle and one lies a little in
    front of the other there. hit: the middle of a dent, whose strands are torn when ``torn``; fields: the openings (x0, x1, z0, z1); over: how far the
    sheet runs on behind their edges."""
    ph = np.radians(38)
    D, N = np.array([np.cos(ph), np.sin(ph), 0]), np.array([-np.sin(ph), np.cos(ph), 0])
    n1, n2, hx, hz = noise(seed, 8, 36, 115), noise(seed + 1, 8, 7, 17), wide / 2, high / 2
    base, per, corners = fields[0][0] - 400 * hx, m.tell["strands"], np.array([D * -strand / 2 + N * thick / 2, D * strand / 2 + N * thick / 2, D * strand / 2 - N * thick / 2])
    kh, jh = int(round((hit[0] - base) / hx)), int(round(hit[1] / hz))
    gone = {(a, b) for a in range(-9, 10) for b in range(-7, 8) if a * a * 0.6 + b * b < torn * rng.uniform(14, 27)} if torn else set()

    def fallen(f, ks, j):
        """The strands of the torn field that are gone: the hole, and whatever hangs on nothing any more."""
        ends = {(k, a): ((k + (k + a) % 2, a), (k + (k + a + 1) % 2, a + 1)) for k in ks for a in j[:-1].tolist() if (k - kh, a - jh) not in gone}
        at, todo, held = {}, [], set()
        for s, two in ends.items():
            for q in two:
                at.setdefault(q, []).append(s)
        for s, two in ends.items():
            if any(not f[0] + 1 < base + a * hx < f[1] - 1 or not f[2] + 1 < b * hz < f[3] - 1 for a, b in two):
                todo.append(s)
        while todo:
            s = todo.pop()
            if s not in held:
                held.add(s)
                todo += [o for q in ends[s] for o in at[q] if o not in held]
        return {(k, a) for k in ks for a in j[:-1].tolist()} - held

    def bulge(x, z, f):
        e = np.clip(np.minimum(np.minimum(x - f[0], f[1] - x), np.minimum(z - f[2], f[3] - z)) / 20, 0, 1)
        e = e * e * (3 - 2 * e)
        return e * (0.45 * n1(x, z) + 0.12 * n2(x, z) - bow * np.exp(-((x - hit[0]) ** 2 + 1.2 * (z - hit[1]) ** 2) / 430))
    for f in fields:
        x0, x1, z0, z1 = f
        j = np.arange(int(np.ceil((z0 - over) / hz - 1e-6)), int(np.floor((z1 + over) / hz + 1e-6)) + 1)
        here = x0 < hit[0] < x1 and z0 < hit[1] < z1
        ks = range(int(np.ceil((x0 - over - base) / hx - 1e-6)), int(np.floor((x1 + over - base) / hx + 1e-6)))
        lost = fallen(f, ks, j) if here and gone else set()
        for k in ks:
            up = (k + j) % 2
            x, z = base + (k + up) * hx, j * hz
            C = np.stack([x, bulge(x, z, f), z], 1) + D * np.where(up == 0, strand / 2, -strand / 2)[:, None] * 0.93
            V = C[:, None] + corners[None]               # (ring, corner, 3)
            keep = np.array([(k, a) not in lost for a in j[:-1].tolist()])
            for r in np.flatnonzero(~keep):              # what is torn also stands off a little
                for e in (r, r + 1):
                    V[e] += np.array([rng.normal(0, 0.17), -rng.uniform(0.14, 1.0), rng.normal(0, 0.14)])
            row = np.clip(rust(x, z) + 0.16 * n1(x * 1.3 + 70, z) + 0.05 * np.sin(k * 2.7), 0.02, 0.93)
            lie = (row[:-1] + row[1:])[keep] / 2             # one row of the picture for a whole strand: it must not lean
            u, i = (j + k * 5) / per, np.flatnonzero(keep)
            for a, b, dv in ((0, 1, 0), (1, 2, 0.06), (2, 0, 0.02)):
                P = np.stack([V[i, a], V[i + 1, a], V[i + 1, b], V[i, b]], 1)
                n = unit(np.cross(P[:, 1] - P[:, 0], P[:, 3] - P[:, 0]))
                s = np.sign((n * (P.mean(1) - V[i].mean(1) * 0.5 - V[i + 1].mean(1) * 0.5)).sum(1))
                n, tg = n * s[:, None], P[:, 1] - P[:, 0]
                wd = np.linalg.norm(np.cross(P[:, 3] - P[:, 0], tg), axis=1) / np.linalg.norm(tg, axis=1) / SC
                sk = ((P[:, 3] - P[:, 0]) * tg).sum(1) / (tg * tg).sum(1) / per                   # the band is cut aslant: its picture must not lean with it
                uv = np.stack([np.stack([u[i], u[i + 1], u[i + 1] + sk, u[i] + sk], 1), np.stack([lie + dv, lie + dv, lie + dv + wd, lie + dv + wd], 1)], 2)
                q = 4 * np.arange(len(i))
                T, turn = np.concatenate([np.stack([q, q + 1, q + 2], 1), np.stack([q, q + 2, q + 3], 1)]), np.r_[s, s] < 0
                T[turn] = T[turn][:, ::-1]
                m.put(P.reshape(-1, 3), np.repeat(n, 4, 0), uv.reshape(-1, 2), T)
            for r in np.flatnonzero(~keep):              # torn strands: closed ends
                for e, sg in ((r, 1), (r + 1, -1)):
                    if (sg > 0 and (r == 0 or not keep[r - 1])) or (sg < 0 and (r == len(keep) - 1 or not keep[r + 1])):
                        continue                         # nothing is left there to close
                    Q, o, T = V[e], np.array([0, 0, sg * 1.0]), np.array([[0, 1, 2]])
                    m.put(Q, np.tile(o, (3, 1)), np.full((3, 2), 0.95), T if np.cross(Q[1] - Q[0], Q[2] - Q[0]) @ o > 0 else T[:, ::-1])


@builder("expanded_metal", group="gratings", doc="""A standing panel of expanded metal: one steel sheet, slit and pulled open to diamonds, clamped between flat bars with bolts in a
         welded frame of square tubes. For cages, gates, machine guards. It faces -y and stands on the ground.""",
         settings=dict(
             width=num(1.2, 0.3, 8.0, "m", "with its frame"),
             height=num(2.0, 0.3, 5.0, "m", "with its frame"),
             opening=num(7.3, 2.0, 20.0, "cm", "height of a diamond; it is a little more than half as wide"),
             strand=num(8, 2, 25, "mm", "width of a strand"),
             thickness=num(2.1, 0.8, 8.0, "mm", "of the sheet"),
             tube=num(7, 3, 14, "cm", "width of the frame's tubes"),
             frame=switch(True, "the frame; without it the bare sheet"),
             field=num(1.3, 0.4, 8.0, "m", "largest opening of the frame: wider and higher panels get bars in between"),
             dent=num(0.0, 0.0, 15.0, "cm", "how deep something has hit it, from the back to the front"),
             torn=num(0.0, 0.0, 1.0, "share", "how much of the sheet is torn out around the dent"),
             rust=num(0.4, 0.0, 1.0, "share", "how far the rust has come on the sheet"),
         ), example='expanded_metal(width=1.4, height=2, dent=4, torn=0.4)')
def expanded_metal(width, height, opening, strand, thickness, tube, frame, field, dent, torn, rust, seed, detail):
    W, H, F = width * 100, height * 100, field * 100
    rng, dust = np.random.default_rng(seed + 8), grime(seed + 51)
    scale = 1 / max(0.35, detail**0.5) if detail < 1 else 1.0                                # fewer, larger diamonds
    high, wide = opening * scale, 0.538 * opening * scale
    fr, sh = Solid("painted_tube", "frame", dust), Solid("painted_mesh", "sheet", dust, strands=max(1, int(round(SC / np.hypot(high / 2, wide / 2)))))
    wd = tube if frame else 0.0
    nx = max(1, int(np.ceil((W - wd) / (F + wd) - 1e-6))) if frame else 1
    nz = max(1, int(np.ceil((H - wd) / (F + wd) - 1e-6))) if frame else 1
    cx, cz = (np.linspace(-W / 2 + wd / 2, W / 2 - wd / 2, nx + 1), np.linspace(wd / 2, H - wd / 2, nz + 1)) if frame else (np.array([-W / 2, W / 2]), np.array([0.0, H]))
    flat = min(5.0, 0.9 * wd, 0.2 * min(np.diff(cx).min(), np.diff(cz).min()))
    fields = []
    rings = max(2, int(round(H / 60)))
    if frame:
        r = min(0.8, 0.12 * wd)
        for i, x in enumerate(cx):
            _tube(fr, [x, 0, -0.2], [x, 0, H], X, wd, wd, r, 0.17 + 0.37 * i, rings)
        for i, (a, b) in enumerate(zip(cx, cx[1:])):
            for k, z in enumerate(cz):
                _tube(fr, [a + wd / 2 - 0.15, 0, z], [b - wd / 2 + 0.15, 0, z], Z, wd, wd * 0.94, r, 0.13 * i + 0.47 * k, 3, (False, False))
                for x in (a + wd / 2, b - wd / 2):       # welds round every joint, both faces
                    for s in (-1, 1):
                        y = s * wd * 0.47
                        _weld(fr, np.array([x, y, z - wd / 2 + 0.5]), np.array([x, y, z + wd / 2 - 0.5]), np.array([0, s, 0.0]), rng, 0.3)
        for a, b in zip(cx, cx[1:]):
            for z0, z1 in zip(cz, cz[1:]):
                x0, x1, y0, y1 = a + wd / 2, b - wd / 2, z0 + wd / 2, z1 - wd / 2
                n = max(3, int((y1 - y0) / 20))
                for xc in (x0 + flat / 2 - 0.05, x1 - flat / 2 + 0.05):                             # the sheet between two flat bars, bolts right through
                    for s in (1, -1):
                        z = np.linspace(y0 + 0.05, y1 - 0.05, n)
                        C = np.stack([xc + rng.normal(0, 0.05, n), s * (0.8 + np.abs(rng.normal(0, 0.04, n))), z], 1)
                        fr.strap(C, np.tile([0, s, 0.0], (n, 1)), np.tile(X, (n, 1)), flat / 2, 0.8, rng.uniform(0, 1) + (z - y0) / SC, mm(306 + (74 - 10 * flat) / 2), SC, 0.1)
                    for z in np.linspace(y0 + min(7, 0.2 * (y1 - y0)), y1 - min(7, 0.2 * (y1 - y0)), max(2, int(round((y1 - y0) / 28)))):
                        c = np.array([xc + rng.normal(0, 0.15), 0, z + rng.normal(0, 0.4)])
                        for s in (1, -1):
                            q, al = rng.integers(10), rng.uniform(0, 6.3)
                            o, x_ = np.array([0, s, 0.0]), np.array([np.cos(al), 0, np.sin(al)])
                            fr.lathe(c + o * 1.2, o, x_, [(0, 0.88), (0.13, 0.86), (0.13, 0.57)], 10, (q + 0.5) / 10, mm(420), (SC, 0.1), 30, disc=True)
                            fr.lathe(c + o * 1.31, o, x_, [(0, 0.61), (0.39, 0.61), (0.47, 0.51), (0.49, 0.003)], 6, (q + 0.5) / 10, mm(420), (SC, 0.1), 20, disc=True)
                fields.append((x0 + flat - 0.4, x1 - flat + 0.4, y0 - 0.1, y1 + 0.1))
    else:
        fields = [(-W / 2, W / 2, 0.0, H)]
    f = max(fields, key=lambda f: f[1] - f[0] + 0.01 * f[3])
    hit = (f[0] + (f[1] - f[0]) * rng.uniform(0.35, 0.65), f[2] + (f[3] - f[2]) * rng.uniform(0.35, 0.6))
    _strands(sh, fields, rng, wide, high, min(strand / 10 * scale, 0.35 * high), thickness / 10, hit, torn, dent, lambda x, z: 0.05 + 1.35 * rust - 0.45 * z / 224, seed + 5, 1.1 * wide if frame else 0.01)
    return [s.piece(0.01) for s in (fr, sh) if s.n]


__all__ = []
