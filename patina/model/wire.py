"""Fences and nets, built the way the machines make them: every wire is a round wire, bent, hooked and twisted. Centimetres inside, x along the
fence, z up, the front looks towards -y."""

from __future__ import annotations

import numpy as np

from patina.model.fabric import Net, ease, grime
from patina.model.looks import look
from patina.model.registry import builder, choice, num, switch, whole
from patina.model.solid import Solid, along, noise, unit

STRIP = 31.5                                             # centimetres of wire on one picture of fence_wire
Z = np.array([0.0, 0.0, 1.0])
X = np.array([1.0, 0.0, 0.0])

AGE = choice("old", ("old", "new"), "old: chalky and rusting for decades; new: a few years outdoors")
for _end, _how in (("", "decades outdoors: chalky zinc, pin holes, rust from the hooks and from below"), ("_new", "a few years old: clear zinc crystals, first pin holes")):
    look("fence_wire" + _end, f"galvanised fence wire, {_how}", (0.315, 0.315), "across: the wire, a hook at every 1/hooks; down: from sound to rusted through, once round a 5 mm wire is 1/20")
    look("fence_post" + _end, f"galvanised steel post, {_how}", (0.27, 0.32), "across: once round the post; down: from the middle of one band to the middle of the next")
    look("fence_post_foot" + _end, f"the lowest 46 cm of the post, where it stands in the damp, {_how}", (0.27, 0.46), "across: once round the post; down: from the lowest band to the ground")
    look("fence_rail" + _end, f"galvanised rail, {_how}", (0.51, 0.51), "across: along the rail; down: four strips, each once round with the underside in its middle; the lowest one is for sleeves and cups")
    look("fence_fittings" + _end, f"bands, tension bars, bolts, {_how}", (0.2, 0.2), "across: along the piece; down: strips for the bands (top and bottom), the standing bar, bolts and cut ends")


def _aged(name: str, age: str) -> str:
    return name + ("_new" if age == "new" else "")


def _arc(c, up, dn, t0, n):
    """n places on the round bend at corner c between the legs towards up and dn, whose straight part ends t0 before the corner. The wire turns by the
    same angle at every one of them, so that no ring shows a corner of its own. Gives (place, 0 to 1 along the bend)."""
    th, m = np.pi - np.arccos(np.clip(up @ dn, -1, 1)), up + dn
    if th < 0.2 or np.linalg.norm(m) < 1e-6:
        return [(c + (up * (1 - 2 * t) if t < 0.5 else dn * (2 * t - 1)) * t0, t) for t in np.linspace(0, 1, n)]
    m = m / np.linalg.norm(m)
    R = t0 / np.tan(th / 2)
    O, x = c + m * R / np.cos(th / 2), unit(up - (up @ m) * m)
    r = R / np.cos(th / 2 / n)
    return [(O - m * r * np.cos(a) - x * r * np.sin(a), i / (n - 1)) for i, a in enumerate(-th / 2 + (np.arange(n) + 0.5) * th / n)]


def soften(P, most: float):
    """Rounds every place of a path that turns by more than ``most`` degrees at once: the corner is cut off, at most three times. Gives the new path
    and, for every place on it, where it lies on the old one (a broken index, for whatever else goes along the path)."""
    P = [np.asarray(p, float) for p in P]
    s = list(np.arange(len(P), dtype=float))
    for _ in range(3):
        d = [unit(b - a) for a, b in zip(P, P[1:])]
        Q, q = [P[0]], [s[0]]
        for i in range(1, len(P) - 1):
            if d[i - 1] @ d[i] > np.cos(np.radians(most)):
                Q.append(P[i])
                q.append(s[i])
                continue
            a, b = np.linalg.norm(P[i] - P[i - 1]), np.linalg.norm(P[i + 1] - P[i])
            cut = 0.3 * min(a, b)
            Q += [P[i] - d[i - 1] * cut, P[i] + d[i] * cut]
            q += [s[i] - (s[i] - s[i - 1]) * cut / a, s[i] + (s[i + 1] - s[i]) * cut / b]
        done = len(Q) + 1 == len(P)
        P, s = [*Q, P[-1]], [*q, s[-1]]
        if done:
            break
    return np.array(P), np.array(s)


def _spirals(m: Solid, net: Net, lo: float, hi: float, side: float, wire: float, hooks: int, sides: int, rings: int, rust: float, broken: int, rng, seed: int):
    """Flat spirals of wire hanging side by side, each hooked round the next: at every bend a wire passes from the front to the back. Twisted barbs at
    the top (height ``hi``), ends folded over at the bottom (``lo``). Gives the lines of the wires, their rows and columns."""
    k_ = wire / 0.35                                                      # what belongs to the wire's thickness
    even = lambda x: 2 * max(1, int(round(x / 2)))  # noqa: E731
    mesh = side * np.sqrt(2)
    nw, nr = even(net.width / (mesh / 2)), even((hi - lo) / (mesh / 2))      # both even: no wire begins or ends on a bar
    q, rowh, sz = net.width / nw, (hi - lo) / nr, mesh / 7.57
    leg = float(np.hypot(q, rowh)) + 0.42 * wire                             # wire from one hook to the next: one stretch of the picture
    tw = None if net.tear is None else int(np.clip(round(net.tear[0] / q - 0.5), 2, nw - 3))
    trow = None if tw is None else int(np.clip(round((hi - net.tear[1]) / rowh), 3, nr - 3))
    loose_rows = 0 if tw is None else min(9, trow - 1)
    cuts = {(int(rng.integers(2, nw - 2)), int(rng.integers(4, nr - 3))) for _ in range(broken)}
    if tw is not None:
        cuts |= {(tw + a, trow - b) for a, b in ((-1, 3), (-1, 8), (1, 5), (2, 5), (-2, 6), (1, 10)) if trow - b > 2 and 1 < tw + a < nw - 2}
    C, R = np.meshgrid(np.arange(nw + 1), np.arange(nr + 1), indexing="ij")
    slow, fine = noise(seed + 21, 9, 36, 115), noise(seed + 22, 9, 13, 31)
    ja = (0.32 * slow(C * q, R * rowh) + 0.1 * fine(C * q, R * rowh) + rng.normal(0, 0.045, C.shape)) * sz
    jb = (0.4 * fine(C * q + 430, R * rowh) + 0.35 * slow(C * q + 430, R * rowh) + rng.normal(0, 0.06, C.shape)) * sz
    ja[[0, -1]] = 0
    jb[[0, -1]] *= 0.4
    jb[:, 0] = rng.normal(0, 0.12, nw + 1) * sz
    jb[:, -1] += (rng.normal(0, 0.3, nw + 1) - 0.2) * sz
    A, B, gap = C * q + ja, hi - R * rowh + jb, rng.uniform(0.52, 0.8, C.shape) * wire
    lev, lev2 = noise(seed + 31, 9, 20, 86), noise(seed + 33, 9, 57, 186)
    hurt = [((k + 0.5) * q, hi - (i + 0.5) * rowh) for k, i in cuts]

    def level(a, b, own):                        # how far the rust has come: more at the ground, at the tear and at broken places
        x = 0.04 + rust + 0.15 * lev(a, b) + 0.12 * lev2(a, b) + rust * np.exp(-np.maximum(b - lo, 0) / 18.6) + 0.2 * rust * np.exp(-np.maximum(hi - b, 0) / 7) + own
        if tw is not None:
            x = x + 0.48 * rust * np.exp(-(((a - net.tear[0]) / 29) ** 2 + (np.maximum(net.tear[1] - b, 0) / 26) ** 2))
        for h in hurt:
            x = x + 0.2 * rust * np.exp(-((a - h[0]) ** 2 + (b - h[1]) ** 2) / 100)
        return x

    h0, fil, tile, paths, dust = 0.62 * wire, 1.25 * wire, hooks * leg, [], m.tint
    for k in range(nw):
        rnd, own = int(rng.integers(0, 1000)), rng.normal(0, 0.13)
        ph, wl = rng.uniform(0, 6.3, 2), rng.uniform(50, 157, 2)
        left, free = tw is None or k <= tw, k == tw
        first = trow - loose_rows if free else 0
        m.tint = grime(seed + 51, rng.uniform(0.84, 1.0) * (1 - rng.uniform(0, 1) * np.array([0, 0.03, 0.075])), 0.8)              # every wire its own shade
        right = lambda i, k=k: (k + i) % 2 == 0  # noqa: E731
        cn, wh, off = [], [], []                 # corners of the zigzag, how far the wire stands off the middle there, how far the corner is bent out
        for i in range(first, nr + 1):
            s = 1 if right(i) else -1
            c = k + 1 if s > 0 else k
            edge, o, db = c in (0, nw), 0.0, 0.0
            g = 3.5 * wire if edge else gap[c, i] + 0.42 * fil
            if tw is not None and 0 < i < trow and ((k == tw - 1 and c == tw) or (k == tw + 1 and c == tw + 1)):        # these loops have lost their neighbour
                g += rng.uniform(-0.7, 0.9) * sz
                db, o = rng.normal(0, 0.45) * sz, rng.choice([1, 1, -1]) * rng.uniform(0.3, 2.1) * sz
            cn.append((A[c, i] + s * g, B[c, i] + db))
            wh.append(1.06 * wire if edge else h0)
            off.append(o)
        cn = np.array(cn)
        n, runs = len(cn), [[]]
        add = lambda p, z, f, x=0.0, runs=runs: runs[-1].append((p[0], p[1], z, f, x))  # noqa: E731
        for j in range(n):
            i = first + j
            s = 1 if right(i) else -1            # towards a right bend the wire runs in front, away from it behind
            if j == 0:
                dn = unit(cn[1] - cn[0])
                if free:                         # the loose end of the wire that was pulled out above; bent further down
                    add(cn[0], -s * h0 * 0.3, i, 0.5)
                    continue
                c = k + 1 if s > 0 else k        # twisted with its neighbour, the ends cut and spread
                ax, turns, tall, f0 = np.array([A[c, 0], B[c, 0]]), 1.5, 3.0 * sz + 1.7 * wire, np.pi if s > 0 else 0.0
                lone = c in (0, nw) or (tw is not None and tw in (k - 1, k + 1) and c == (tw if k < tw else tw + 1))
                lean, L, r, sp = 0.1 * lev(ax[0], 3), tall * (1 + 0.08 * lev(ax[0], 60)), 0.53 * wire, rng.uniform(0.4, 0.7) * k_
                f = f0 + 2 * np.pi * turns
                tip = [(ax[0] + np.cos(f) * (r + sp * 0.95) + lean * (L + 0.8 * k_), ax[1] + 1.1 * k_ + L + rng.uniform(-0.15, 0.15) * k_, np.sin(f) * (r + sp * 0.7), i - 0.05 - (L + 1.1 * k_) / leg, 0.28)]
                for t in np.linspace(1, 0, 10):
                    f = f0 + 2 * np.pi * turns * t
                    tip.append((ax[0] + np.cos(f) * r + lean * L * t, ax[1] + 0.3 * k_ + L * t, np.sin(f) * r, i - 0.05 - L * t / leg, 0.28))
                runs[-1] += tip[-4:] if lone else tip
                add(cn[0] + dn * (fil + wire), -s * h0, i + 0.1)
                continue
            up = unit(cn[j - 1] - cn[j])
            hz = wh[j]
            if j == n - 1:                       # folded over at the bottom
                o = np.array([s * 0.7071, 0.7071])
                c0, t0 = cn[j] + np.array([s * 0.1, -0.28 if s > 0 else 0.02]) * k_, fil * (1.5 if s > 0 else 1.1)
                p0, p1, z0, z1 = c0 + up * t0, c0 + o * t0, s * h0, -s * (h0 + 1.15 * wire)
                for t in np.linspace(0, 1, 6):
                    add((1 - t) ** 2 * p0 + 2 * t * (1 - t) * c0 + t * t * p1, z0 + (z1 - z0) * t * t * (3 - 2 * t), i + (t - 0.5) * 0.12, 0.3)
                add(p1 + o * rng.uniform(0.8, 1.4) * k_, z1 * 1.15, i + 0.25, 0.3)
                continue
            dn = unit(cn[j + 1] - cn[j])
            t0 = fil if hz == h0 else 1.43 * wire
            p0, p1 = cn[j] + up * t0, cn[j] + dn * t0
            big = (1.6 if tw is not None and abs(k - tw) < 5 and i < trow + 3 else 1.0) * sz
            if (k, i - 1) in cuts:               # comes up from a break: the end is bent out of the net and curled
                o, long, b = unit(up + rng.normal(0, 0.35, 2)), rng.uniform(1.6, 2.6) * big, rng.choice([1, 1, -1]) * rng.uniform(1.1, 1.9) * big
                for t in np.linspace(1, 0.15, 7):
                    add(p0 + up * long * t * 0.8 + (o - up) * long * t * t - up * 0.35 * long * t**4, s * hz + b * t * t, i - long / leg * t, 0.36)
            for p, t in _arc(cn[j], up, dn, t0, rings):
                add(p, s * hz * np.cos(np.pi * t) + off[j], i + (t - 0.5) * 1.6 * t0 / leg)
            if (k, i) in cuts:
                o, long, b = unit(dn + rng.normal(0, 0.35, 2)), rng.uniform(1.6, 2.8) * big, rng.choice([1, 1, -1]) * rng.uniform(1.1, 2.0) * big
                for t in np.linspace(0.15, 1, 7):
                    add(p1 + dn * long * t * 0.8 + (o - dn) * long * t * t - dn * 0.35 * long * t**4, -s * hz + b * t * t, i + long / leg * t, 0.36)
                runs.append([])
        for r in runs:
            r = np.array(r)
            ab, w, x = r[:, :2].copy(), r[:, 2].copy(), r[:, 4].copy()
            drift = own + 0.1 * np.sin(ab[:, 1] * 2 * np.pi / wl[0] + ph[0]) + 0.07 * np.sin(ab[:, 1] * 2 * np.pi / wl[1] + ph[1])
            if free:                             # above the opening it stands free: keeps the kinks of the weave, swings out to the front and rolls up
                u = np.clip(ab[:, 1] - (hi - trow * rowh) - 1.4, 0, None)
                bow = 24 - 0.2 * u
                th, c0 = u / bow, (tw + 0.5) * q
                ab[:, 0] = c0 + (ab[:, 0] - c0) * (1 - 0.55 * np.clip(u / 26, 0, 1)) + 0.05 * u + 1.7 * np.sin(u * 0.11)
                ab[:, 1] -= u - bow * np.sin(th)
                w = w * np.cos(th) + bow * (1 - np.cos(th))
                x += 0.008 * u
            P, N = net.at(ab[:, 0], ab[:, 1], w, left)
            paths.append(P)
            s_, end, mid = along(P), np.flatnonzero(r[:, 4] > 0), np.flatnonzero(r[:, 4] == 0)
            if len(mid):
                for e in end:                    # barbs, folded and broken ends: the picture lies on them by their true length
                    near = mid[np.abs(mid - e).argmin()]
                    r[e, 3] = r[near, 3] + (s_[e] - s_[near]) / leg
            if len(end):                         # and the rust there fades slowly along the wire: a quick change would drag the picture into streaks
                x += rust * (2 * r[end, 4][None] - 0.042 * np.abs(s_[:, None] - s_[end][None])).max(1).clip(0) - r[:, 4]
            if free:
                T, c_ = unit(np.gradient(P, axis=0)), np.where(u > 0, np.cos(th), 1)[:, None]
                N = unit(N * c_ + Z * np.where(u > 0, np.sin(th), 0)[:, None])
                N = unit(N - (N * T).sum(1, keepdims=True) * T)
            v = 0.03 + 0.93 * np.clip(level(ab[:, 0], ab[:, 1], drift) + x, 0, 1)
            P, s_ = soften(P, 66.0)
            on = lambda y, s_=s_: np.interp(s_, np.arange(len(y)), y)  # noqa: E731
            m.tube(P, N[0], wire / 2, (on(r[:, 3]) + rnd) / hooks, on(v), np.pi * wire / tile, sides, (0, 0), 0.8, cut=(np.array([rnd * 0.37 % 1, 0.9]), np.array([rnd * 0.61 % 1, 0.93]), tile))
    m.tint = dust
    return dict(paths=paths, rowh=rowh, columns=A[1::2, 0], rows=nr)


def _tie(m, C, ax, radius, rust, rng, hooked=True):
    """A turn of soft wire round a rail; C on its axis, ax its direction. hooked: both ends grip the net in front."""
    f = np.array([0.0, -1.0, 0.0])
    f = unit(f - (f @ ax) * ax)
    g, r, n = np.cross(ax, f), radius + 0.2, 13
    th, s = np.linspace(-0.42 * np.pi, 1.5 * np.pi, n), np.linspace(-0.5, 0.5, n) * (1.6 + rng.uniform(-0.3, 0.6))
    P = [C + ax * s[i] + (f * np.cos(th[i]) + g * np.sin(th[i])) * r for i in range(n)]
    a, b = P[0], P[-1]
    if hooked:
        head = [a + f * 1.07 - g * 0.7, a + f * 0.7 - g * 0.14]
        tail = [b + f * 0.8 - g * 0.36, b + f * 1.43 - g + ax * 0.43, b + f * 1.29 - g * 1.86 + ax * 1.14]
    else:
        u = rng.uniform(0.9, 2.3, 2)
        head = [a + f * 1.3 * u[0] - g * 1.9 * u[1] + ax * 0.6, a + f * 0.7 * u[0] - g * 0.7 * u[1]]
        tail = [b + f * 0.7 * u[1] - g * 1.1, b + f * 1.1 * u[1] - g * 2.0 * u[0] - ax * 0.7]
    P = soften(head + P + tail, 32.0)[0]
    s = along(P)
    m.tube(P, ax, 0.18, s / STRIP + rng.uniform(0, 1), np.clip(0.1 + rust * rng.uniform(0.6, 1.2), 0, 0.9), np.pi * 0.36 / STRIP, 6, (0, 0), 0.8,
           cut=(np.array([rng.uniform(0, 1), 0.9]), np.array([rng.uniform(0, 1), 0.93]), STRIP))


def _bolt(m, C, y, u, h):
    """A carriage bolt through both ears of a clamp: domed head on one side, washer, nut and the thread's end on the other. y: its direction, h: half
    of what it holds."""
    k = int(u * 4) % 4
    u, s = k // 2 * 0.5, (20.0, 0.25)
    m.lathe(C - y * h, -y, Z, [(0, 0.89), (0.14, 0.89), (0.37, 0.74), (0.54, 0.43), (0.6, 0.003)], 12, u + 0.065, 0.5625 + 0.125 * (k % 2), s, disc=True)
    m.lathe(C + y * h, y, Z, [(0, 0.86), (0.14, 0.86), (0.14, 0.43)], 12, u + 0.14, 0.5, s, 30)
    m.lathe(C + y * (h + 0.14), y, Z, [(0, 0.63), (0.06, 0.71), (0.51, 0.71), (0.6, 0.61), (0.6, 0.29)], 6, u + 0.185, 0.5, s, 20)
    m.lathe(C + y * (h + 0.69), y, Z, [(0, 0.34), (0.54, 0.34), (0.63, 0.26), (0.63, 0.0)], 8, u + 0.25, 0.5, s, 30)


def _clamp(m, post, z, side, yb, u, bar, radius):
    """A flat band round the post, 22 mm wide: its two ends reach past the standing bar, a bolt behind the bar keeps it from being pulled out. side: +1
    when the net lies towards +x; yb: where the bar stands; bar: how far it is from the post's middle."""
    th = 0.25
    r, g = radius + th / 2 + 0.02, 0.25 + th / 2 + 0.015
    ring = np.array([np.array([np.cos(t) * r, np.sin(t) * r]) for t in np.linspace(-0.12, 2 * np.pi - 0.78, 25)])
    P = np.concatenate([[[x, yb + g] for x in (bar + 3.9, bar + 2.3, bar - 1.0, bar - 1.4)], ring, [[x, yb - g] for x in (bar - 1.4, bar - 1.0, bar + 2.3, bar + 3.9)]])
    t = unit(np.gradient(P, axis=0))
    out, L = np.stack([t[:, 1], -t[:, 0]], 1), along(P)
    w = lambda q: np.stack([q[:, 0] * side, q[:, 1], np.zeros(len(q))], 1)  # noqa: E731
    C, n, i = post + w(P) + [0, 0, z], len(P), int(round(u / 0.29))
    m.strap(C, w(out), np.repeat(Z[None], n, 0), 1.1, th, (2 * L / L[-1] if i % 4 < 2 else 2 - 2 * L / L[-1]), 0.75 * (i % 2), 20, 0.17, ends=(0.36, 0.625))
    _bolt(m, post + np.array([(bar + 2.35) * side, yb, z]), np.array([0.0, 1.0, 0]), u, g + th / 2)


def _cup(rail, m, post, e, d, u, rr, rp, over=0.0):
    """A pressed cup that takes the end of the rail (e, running along d), on a band of its own round the post."""
    rail.lathe(e, d, Z, [(0, 0.43), (0, rr + 0.11), (0.17, rr + 0.34), (3.3, rr + 0.34), (3.5, rr + 0.49), (3.86, rr + 0.49), (3.97, rr + 0.37), (3.97, rr + 0.06)], 18, 0.5 + 0.25 * (d[0] > 0), 0.875, (51, 0.25), 40)
    t = np.linspace(0, 2 * np.pi, 29)
    o = np.stack([np.cos(t), np.sin(t), 0 * t], 1)
    C, s = post + [0, 0, e[2]], np.sign(d[0])
    m.strap(C + o * (rp + 0.16 + over), o, np.repeat(Z[None], 29, 0), 1.1, 0.26, t / np.pi, 0.75 * (d[0] > 0), 20, 0.17, closed=True)
    f = unit(np.array([-s * 0.55, -1.0, 0]))
    _bolt(m, C + f * (rp + 0.29 + over), -f, u + 0.37, 0.03)


def _flip(m, k):
    """The pieces put since number k show the picture turned by a quarter."""
    for i in range(k, len(m.UV)):
        m.UV[i] = m.UV[i][:, ::-1]


def _post(pipe, foot, at, radius, top, bands, step, sides, rng):
    """A steel pipe with a pressed cap; the picture's rust runs down from every band. bands: their heights from above."""
    def length(m, za, zb, y, n):
        k, z = len(m.UV), np.linspace(za, zb, n)[::-1]
        m.tube(at + np.stack([0 * z, 0 * z, z], 1), X, radius, y(z), rng.uniform(0, 1), rng.choice([-1.0, 1.0]), sides, (None, None))
        _flip(m, k)
    s = radius / 3.0
    neck = top - 5.2 * s
    length(pipe, neck, bands[0], lambda z: 1 - (z - bands[0]) / step, 3)
    for za, zb in zip(bands[:-1], bands[1:]):
        length(pipe, za, zb, lambda z, za=za: (za - z) / step, 4)
    deep = max(bands[-1] + 3, 30.0)
    length(foot, bands[-1], -12.0, lambda z: 1 - np.abs(1 - (bands[-1] - z) / deep), 9)
    k = len(pipe.UV)
    pipe.lathe(at + Z * (top - 6.6 * s), Z, X, np.array([(0, 3.02), (0, 3.3), (0.12, 3.42), (2.5, 3.42), (2.75, 3.36), (3.0, 3.2), (3.9, 3.02), (4.9, 2.6), (5.7, 1.95), (6.25, 1.1), (6.5, 0.002)]) * s, sides, 0.985, 0.3, (-step, 1.0), 48)
    _flip(pipe, k)


def strand(m, A, B, sag, rust, rng, sides=5, spacing=10.0, wire=0.25):
    """Barbed wire that hangs from A to B, ``sag`` cm lower in the middle."""
    long = float(np.linalg.norm(B - A))
    n = max(8, int(long / 0.95))
    t = np.linspace(0, 1, n)
    wave = noise(int(rng.integers(1, 1 << 30)), 5, 60, 200)
    C = A + (B - A) * t[:, None] - Z * (4 * sag * t * (1 - t))[:, None]
    C[1:-1] += np.stack([0 * t, 0.5 * wave(t * long, 0), 0.5 * wave(t * long, 90)], 1)[1:-1] * np.minimum(1, np.minimum(t, 1 - t)[1:-1] * long / 20)[:, None]
    barbs(m, C, rust, rng, sides, spacing, wire)


def barbs(m, C, rust, rng, sides=5, spacing=10.0, wire=0.25):
    """Barbed wire along C, points about 1 cm apart: two wires twisted round each other, every ``spacing`` cm two short ones wrapped round them with four points."""
    n, long = len(C), float(along(C)[-1])
    t = along(C) / long
    T = unit(np.gradient(C, axis=0))
    U = unit(Z - (T @ Z)[:, None] * T)
    V, a = np.cross(T, U), t * long / 7.6 * 2 * np.pi + rng.uniform(0, 6)
    L, slow = along(C), noise(int(rng.integers(1, 1 << 30)), 6, 40, 160)
    level = np.clip(0.06 + rust + 0.16 * slow(L, 0), 0.04, 0.95)
    for s in (0, np.pi):
        o = U * np.cos(a + s)[:, None] + V * np.sin(a + s)[:, None]
        m.tube(C + o * wire * 0.52, o[0], wire / 2, L * 1.02 / STRIP + rng.uniform(0, 1), level, np.pi * wire / STRIP, sides, (0, 0), 0.8, cut=(np.array([0.3, 0.9]), np.array([0.6, 0.9]), STRIP))
    b = wire * 0.86
    for x in np.arange(spacing * rng.uniform(0.3, 0.9), long - spacing * 0.3, spacing):
        x += rng.normal(0, 0.06 * spacing)
        i = int(np.clip(x / long * (n - 1), 1, n - 2))
        f0 = rng.uniform(0, 2 * np.pi)
        for e in (0, 1):                         # two short wires, each once and a half round both, their cut ends standing off
            th = f0 + e * np.pi / 2 + np.linspace(0, 3 * np.pi, 10)
            r = wire * 1.04 + b * 0.5
            P = C[i] + T[i] * ((np.arange(10) / 9 - 0.5) * 2.6 * b + (e - 0.5) * 2.7 * b)[:, None] + (U[i] * np.cos(th)[:, None] + V[i] * np.sin(th)[:, None]) * r
            for k, end in ((0, 0), (9, 1)):
                out = unit(P[k] - C[i] - T[i] * ((P[k] - C[i]) @ T[i]))
                go = unit(P[1] - P[0]) * -1 if end == 0 else unit(P[-1] - P[-2])
                tip = P[k] + (go * 1.0 + out * 0.35 + T[i] * rng.normal(0, 0.15)) * rng.uniform(1.0, 1.35)
                P = np.concatenate([[tip], P]) if end == 0 else np.concatenate([P, [tip]])
            m.tube(P, T[i], b / 2, along(P) / STRIP + rng.uniform(0, 1), min(0.95, level[i] + 0.12), np.pi * b / STRIP, 4, (0, 0), 1.6, cut=(np.array([0.2, 0.9]), np.array([0.7, 0.9]), STRIP))


@builder("chain_link", group="fences and nets", doc="""A chain-link fence panel: spirals of wire hooked into each other, twisted barbs on top, tied to a pipe rail, held at
         both ends by a flat bar in clamps with bolts. Put panels side by side with posts="left" and close the row with one that has both.""",
         settings=dict(
             width=num(3.0, 0.5, 12.0, "m", "from the middle of one post to the middle of the next"),
             height=num(1.8, 0.5, 5.0, "m", "of the net's upper edge"),
             opening=num(5.0, 2.0, 15.0, "cm", "side of a diamond; small ones cost many triangles"),
             wire=num(3.5, 1.5, 8.0, "mm", "thickness of the wire"),
             age=AGE,
             rust=num(0.5, 0.0, 1.0, "share", "how far the rust has come on the wire"),
             slack=num(0.4, 0.0, 1.0, "share", "how loosely the net hangs"),
             tear=num(0.0, 0.0, 0.8, "share", "torn open from the top, down to this share of the height; the corner beside it rolls over to the front"),
             tear_at=num(0.7, 0.25, 0.75, "share", "where along the panel it is torn or the rail is bent"),
             bent=num(0.0, 0.0, 0.35, "share", "the rail is bent down by this share of the height"),
             pushed=num(0.0, -40.0, 40.0, "cm", "the foot of the net is pushed out to the front (or the back: below 0)"),
             broken=whole(0, 0, 60, "single wires that are broken somewhere"),
             posts=choice("both", ("both", "left", "right", "none"), "which posts are part of it"),
             rail=switch(True, "a pipe along the top; without it the net ends free"),
             barbed=whole(0, 0, 5, "strands of barbed wire on slanted arms above it"),
         ), example='chain_link(width=3, height=1.8, tear=0.35, broken=6)')
def chain_link(width, height, opening, wire, age, rust, slack, tear, tear_at, bent, pushed, broken, posts, rail, barbed, seed, detail):
    W, H, d = width * 100, height * 100, wire / 10
    rng = np.random.default_rng(seed + 3)
    rp, rr, gap = 3.8, 2.05, 7.1                                              # radius of post and rail, middle of the post to the standing bar
    sides, rings, turn = max(4, int(round(6 * detail))), max(3, int(round(4 * detail**0.5))), max(10, int(round(26 * detail**0.5)))
    dust, name = grime(seed + 51), lambda n: _aged(n, age)
    hooks = max(2, int(round(STRIP / (opening + 0.42 * d))))
    wr, pipe, foot = Solid(name("fence_wire"), "wire", dust, hooks=hooks), Solid(name("fence_post"), "post", dust), Solid(name("fence_post_foot"), "post foot", dust)
    bars, fit = Solid(name("fence_rail"), "rail", dust), Solid(name("fence_fittings"), "fittings", dust)
    lo, zr = 3.0, H - 1.4
    # the rail: straight, or with one bend where it was hit, creased there
    hit = tear_at * W
    pts = np.array([[x, 0, zr] for x in (0, hit, W)], float)
    pts[1, 2] -= bent * H
    pts[1, 1] += bent * 22
    line, shape = [], []
    kinked = bent > 0.004
    spread = min(24.0, 0.3 * W)
    for i, p in enumerate(pts):
        if i != 1:
            line.append(p)
            shape.append(np.ones(17))
            continue
        a, b = unit(pts[0] - p) * spread, unit(pts[2] - p) * spread
        angle = np.degrees(np.arccos(np.clip(-unit(a) @ unit(b), -1, 1)))
        for t in (0, 0.12, 0.24, 0.34, 0.42, 0.5, 0.58, 0.66, 0.76, 0.88, 1) if kinked else (0, 1):
            line.append((1 - t) ** 2 * (p + a) + 2 * t * (1 - t) * p + t * t * (p + b))
            s, th = np.exp(-(((t - 0.5) / 0.13) ** 2)) * np.clip((angle - 9) / 10, 0, 1), 2 * np.pi * np.arange(17) / 16
            shape.append(1 - s * (0.34 * np.clip(np.cos(th - np.pi), 0, 1) ** 2 - 0.13 * np.abs(np.sin(th)) ** 2))
    line, shape = np.array(line), np.array(shape)
    axis = lambda x: np.interp(x, line[:, 0], line[:, 2])  # noqa: E731
    back = lambda x: np.interp(x, line[:, 0], line[:, 1])  # noqa: E731
    # how the net hangs
    n0, n1 = gap, W - gap
    y = -(rr + 0.18 + 1.2 * d) if rail else -(2.4 + 0.6 * d)
    torn = None if tear < 0.03 else (tear_at * W - n0, H - tear * H)
    net = Net(n1 - n0, H, y, slack, torn, seed, n0)
    if pushed:
        net.push(0.5 * net.width, 0.12 * H, -pushed, 0.33 * min(net.width, 1.4 * H))
    roll = None
    if torn:
        roll = max(12.0, torn[0] - 1.1 * tear * H)
        net.free = lambda a: ease((np.asarray(a, float) - roll) / 45) * ease((torn[0] + 6 - np.asarray(a, float)) / 12 + 0.4)
    if rail:
        net.ride(axis, y, 1.4)
    if torn:
        net.peel((roll + 18, H + 1.4), (torn[0], torn[1] + 8), 16.0)
    net.settle()
    hi = H - 0.2
    info = _spirals(wr, net, lo, hi, opening, d, hooks, sides, rings, rust, broken, rng, seed)
    # the rail with its sleeve, the ties
    if rail:
        L = along(line)
        mid = int(np.argmin(np.abs(line[:, 0] - (0.42 * W if not kinked else hit * 0.5))))
        cut = min(max(mid, 1), len(line) - 2)
        ends = line[[0, -1]] + np.array([[rp + 0.4, 0, 0], [-rp - 0.4, 0, 0]])
        run = line.copy()
        run[[0, -1]] = ends
        for a, b, k, o in ((0, cut + 1, 1, 0.0), (cut, len(line), 2, 0.45)):
            fine = np.concatenate([np.linspace(run[i], run[i + 1], max(2, int(np.linalg.norm(run[i + 1] - run[i]) / 40) + 1))[:-1] for i in range(a, b - 1)] + [run[b - 1:b]])
            sh = np.stack([np.interp(along(fine), along(run[a:b]), shape[a:b, j]) for j in range(17)], 1)
            bars.tube(fine, -Z, rr, along(fine) / 51 + o, (k + 0.5) / 4, 0.25, 16, (None, None), shape=sh if kinked else None, follow=True)
        s = L[cut] + np.array([-6.6, -6.5, -6.3, -2.9, 0, 2.9, 6.3, 6.5, 6.6])
        bars.tube(np.stack([np.interp(s, L, line[:, i]) for i in range(3)], 1), -Z, rr + np.array([0, 0.19, 0.27, 0.27, 0.21, 0.27, 0.27, 0.19, 0]), (s - L[cut]) / 51 + 0.18, 0.875, 0.25, 18, (None, None), follow=True)
        tops = np.array([net.at([a], [hi], [0.0], torn is None or a < torn[0])[0][0, 0] for a in info["columns"]])
        for x in np.arange(18.0, W - 12, 30.0):
            off = torn is not None and roll + 12 < x - n0 < torn[0] + 4
            if not off:                          # round the rail and one twisted pair
                x = tops[np.abs(tops - x).argmin()] + rng.uniform(-0.35, 0.35)
            if not off or rng.random() < 0.6:
                at = np.array([x, back(x), axis(x)])
                _tie(wr, at, unit(np.array([6, back(x + 3) - back(x - 3), axis(x + 3) - axis(x - 3)])), rr, rust, rng, not off)
    # the standing bars through the last loops, the clamps, the posts
    top = H + 13
    per = max(2, int(round(32.5 / info["rowh"])))
    rows = np.arange(4, info["rows"] - 3, per)
    rows = rows[(hi - rows * info["rowh"] > 30) | (rows == 4)] if len(rows) else np.array([2])                # the lowest band stays out of the damp
    prng, u = np.random.default_rng(seed + 8), 0.0
    for lf, a, px, have in ((True, 0.0, 0.0, posts in ("both", "left")), (False, net.width, W, posts in ("both", "right"))):
        b = np.r_[lo - 2.4, np.linspace(lo + 6, hi + 0.8, max(6, int(H / 14)))]
        P, N = net.at(a, b, 0.0, lf)
        t = unit(np.gradient(P, axis=0))
        S = unit(np.cross(N, t))
        yy = (b - hi) / info["rowh"]
        fit.strap(P, N, S, 0.94, 0.5, yy / 4 + 0.25 * lf, 0.25, 20, 0.1, ends=(0.86, 0.625))
        if not have:
            continue
        at = np.array([px, 0.0, 0.0])
        q = net.at(np.full(len(rows), a), hi - (rows + lf) * info["rowh"], 0.0, lf)[0]
        for c in q:
            u += 0.29
            _clamp(fit, at, c[2], 1 if lf else -1, c[1], u, abs(c[0] - px), rp)
        bands = np.r_[zr, q[:, 2]] if rail else q[:, 2]
        _post(pipe, foot, at, rp, top, bands, per * info["rowh"], turn, prng)
        if rail:
            far = unit(line[1] - line[0]) if lf else unit(line[-2] - line[-1])
            _cup(bars, fit, at, at + Z * zr + far * (rp + 0.35), far, 0.4 + 0.2 * lf, rr, rp, 0.0 if lf else 0.29)
    if barbed:                                   # slanted arms on the posts, the strands between them
        arm = np.array([0.0, -0.7071, 0.7071])
        reach = 9.0 + 11.0 * barbed
        for px, have in ((0.0, posts in ("both", "left")), (W, posts in ("both", "right"))):
            if have:
                foot0 = np.array([px, 0, top - 3.5])
                fit.strap(foot0 + arm * np.linspace(0, reach, 5)[:, None], np.repeat(X[None], 5, 0), np.repeat(np.cross(arm, X)[None], 5, 0), 1.7, 0.5, np.linspace(0, reach / 20, 5), 0.25, 20, 0.1, ends=(0.86, 0.625))
        for i in range(barbed):
            c = np.array([0, 0, top - 3.5]) + arm * (reach - 2.5 - 11.0 * i) + np.array([0, 0, 0.0])
            strand(wr, c - X * 0.8, c + X * (W + 0.8), rng.uniform(1.0, 3.5) + 3 * slack, rust, rng, max(4, sides - 1))
    move = np.array([-W / 200, 0, 0])
    out = [s.piece(0.01) for s in (wr, pipe, foot, bars, fit) if s.n]
    for p in out:
        p.P += move
    return out


__all__ = ["barbs", "soften", "strand"]
