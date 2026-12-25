"""Round and flat solids: tubes, turned shapes, flat bars, bars of any profile. A ``Solid`` collects them as one Piece.

Neighbouring rings share corners and never stand twisted against each other, normals are those of the real round thing, and the texture runs along
the piece without stretching. Any unit of length will do; ``piece(scale=...)`` turns it into metres.
"""

from __future__ import annotations

import numpy as np

from patina.model.registry import Piece


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def along(P) -> np.ndarray:
    """The way from the first point, for every point of a line."""
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.asarray(P, float), axis=0), axis=1))]


def carry(X, t):
    """X taken along the directions t (n, 3): the first one is made perpendicular, every next one is turned just as the direction turns, so that
    neighbouring rings never stand twisted against each other."""
    out = np.empty_like(t)
    x = X - (X @ t[0]) * t[0]
    if np.linalg.norm(x) < 0.2:                                # the given direction runs along the wire: any other will do
        e = np.eye(3)[np.abs(t[0]).argmin()]
        x = e - (e @ t[0]) * t[0]
    out[0] = x / np.linalg.norm(x)
    for i in range(1, len(t)):
        x, v, c = out[i - 1], np.cross(t[i - 1], t[i]), t[i - 1] @ t[i]
        if c > -0.98:
            x = x * c + np.cross(v, x) + v * (v @ x) / (1 + c)
        x = x - (x @ t[i]) * t[i]
        out[i] = x / np.linalg.norm(x)
    return out


def bend(C, length, n=4):
    """Every corner of the line C becomes a round bend that begins ``length`` before it: cold bent bars have no sharp corners."""
    C = np.asarray(C, float)
    out = [C[0]]
    for i in range(1, len(C) - 1):
        a, b = C[i] + unit(C[i - 1] - C[i]) * length, C[i] + unit(C[i + 1] - C[i]) * length
        out += [(1 - t) ** 2 * a + 2 * t * (1 - t) * C[i] + t * t * b for t in np.linspace(0, 1, n)]
    return np.array([*out, C[-1]])


def noise(seed: int, waves: int = 7, shortest: float = 20.0, longest: float = 70.0):
    """A slow, smooth field of about -1 to 1 over two lengths: f(a, b). The sum of a few waves in random directions."""
    r = np.random.default_rng(seed)
    long, way, start = r.uniform(shortest, longest, waves), r.uniform(0, 2 * np.pi, waves), r.uniform(0, 2 * np.pi, waves)
    return lambda a, b: sum(np.sin((np.cos(way[i]) * a + np.sin(way[i]) * b) * 2 * np.pi / long[i] + start[i]) for i in range(waves)) / np.sqrt(waves)


class Solid:
    def __init__(self, look: str, name: str = "", tint=None, **tell):
        """look: the name of the texture, tell: values for its recipe. tint: function of places and normals (n, 3) that gives colours (n, 3) to
        multiply with; may be changed between pieces."""
        self.look, self.name, self.tint, self.tell = look, name, tint, tell
        self.P, self.N, self.UV, self.T, self.C, self.n = [], [], [], [], [], 0

    def put(self, P, N, UV, T) -> None:
        self.P.append(np.asarray(P, float))
        self.N.append(unit(N))
        self.UV.append(np.asarray(UV, float))
        self.T.append(np.asarray(T, int) + self.n)
        self.n += len(P)
        self.C.append(np.ones((len(P), 3)) if self.tint is None else self.tint(self.P[-1], self.N[-1]))

    @property
    def triangles(self) -> int:
        return sum(len(t) for t in self.T)

    def piece(self, scale: float = 1.0) -> Piece:
        C = np.clip(np.concatenate(self.C), 0, 1)
        return Piece(self.look, np.concatenate(self.P) * scale, np.concatenate(self.N), np.concatenate(self.UV), np.concatenate(self.T),
                     None if np.all(C == 1) else C, name=self.name, tell=self.tell)

    def tube(self, P, up, radius, u, v, around, sides=6, caps=(0, 0), skew=0.0, shape=None, follow=False, cut=None, twist=None) -> None:
        """A round bar along P (n, 3).

        up      direction of corner 0 at the first ring; from there the frame is carried along. follow: corner 0 looks towards ``up`` at every ring
                (pipes whose texture has an underside; ``up`` must never run along P)
        radius  a number or (n,). shape (n, sides + 1): an extra factor on it (dents)
        u, v    (n,) the place on the picture; around: how far one turn goes in v
        caps    length of the rounded ends in radii (0 flat, None open). skew: flat ends are cut at a slant (radii)
        cut     (place on the picture for the first end, for the last end, width of the picture): flat ends show a level piece of it instead of the
                border of the texture drawn together to a point
        twist   (n,) how far every ring is turned, in radians (a twisted square rod: sides=4)"""
        P = np.asarray(P, float)
        n = len(P)
        d = unit(np.diff(P, axis=0))
        a, b = np.concatenate([d[:1], d]), np.concatenate([d, d[-1:]])
        t = unit(a + b)
        up = np.broadcast_to(np.asarray(up, float), P.shape)
        X = unit(up - (up * t).sum(1, keepdims=True) * t) if follow else carry(up[0], t)
        Y = np.cross(t, X)
        th = 2 * np.pi * np.arange(sides + 1) / sides
        r = np.broadcast_to(np.asarray(radius, float), (n,))
        a_ = th[None] + (0 if twist is None else np.asarray(twist, float)[:, None])
        o = np.cos(a_)[..., None] * X[:, None] + np.sin(a_)[..., None] * Y[:, None]
        bd, c = unit(b - a), np.sqrt(np.clip((1 + (a * b).sum(1)) / 2, 0.25, 1))
        k = (o * bd[:, None]).sum(2, keepdims=True) * np.where(np.linalg.norm(b - a, axis=1) > 1e-6, 1 / c - 1, 0)[:, None, None]
        f = r[:, None] if shape is None else r[:, None] * shape
        V, N = P[:, None] + (o + k * bd[:, None]) * f[..., None], o.copy()
        if shape is not None or np.ptp(r) > 1e-9:              # the normals of the real surface
            du = np.gradient(V, axis=0)
            q = np.concatenate([V[:, -2:-1], V, V[:, 1:2]], 1)
            m = unit(np.cross(q[:, 2:] - q[:, :-2], du))
            N = m * np.sign((m * o).sum(2, keepdims=True))
        if skew:
            V[0] -= t[0] * (np.cos(th) * skew * r[0])[:, None]
            V[-1] += t[-1] * (np.cos(th) * skew * r[-1])[:, None]
        u, v = np.broadcast_to(u, (n,)), np.broadcast_to(v, (n,))
        uv = np.stack(np.broadcast_arrays(u[:, None], v[:, None] + around * (th / (2 * np.pi) - 0.5)[None]), -1)
        w = sides + 1
        i = (np.arange(n - 1)[:, None] * w + np.arange(sides)[None]).ravel()
        self.put(V.reshape(-1, 3), N.reshape(-1, 3), uv.reshape(-1, 2), np.concatenate([np.stack([i, i + 1, i + w], 1), np.stack([i + 1, i + w + 1, i + w], 1)]))
        for e, sg, cap in ((0, -1, caps[0]), (n - 1, 1, caps[1])):
            if cap is None:
                continue
            R, axis = V[e, :sides], t[e] * sg
            if cap == 0:
                if skew:
                    axis = unit(np.cross(R[1] - R[0], R[sides // 2] - R[0]))
                    axis = axis * np.sign(axis @ t[e]) * sg
                j = np.arange(1, sides - 1)
                T = np.stack([0 * j, j, j + 1], 1)
                level = uv[e, :sides] if cut is None else cut[e > 0] + np.stack([(R - P[e]) @ X[e], (R - P[e]) @ Y[e]], 1) / cut[2]
                self.put(R, np.repeat(axis[None], sides, 0), level, T if sg > 0 else T[:, ::-1])
            else:
                j = np.arange(sides)
                T = np.stack([j, (j + 1) % sides, 0 * j + sides], 1)
                self.put(np.concatenate([R, (P[e] + axis * cap * r[e])[None]]), np.concatenate([o[e, :sides] + axis * 0.6, axis[None]]),
                         np.concatenate([uv[e, :sides], [[u[e] + sg * 0.01, v[e]]]]), T if sg > 0 else T[:, ::-1])

    def lathe(self, base, axis, X, profile, sides, u0, v0, scale, hard=40.0, disc=False) -> None:
        """profile (m, 2) = (height, radius) turned round ``axis``; corners sharper than ``hard`` degrees stay sharp. scale: (size of the picture along
        the profile, share of it for one turn). disc: the texture lies on it like a cloth, (u0, v0) at the tip."""
        axis, X = unit(axis), unit(X)
        X = unit(X - (X @ axis) * axis)
        Y, p, th = np.cross(axis, X), np.asarray(profile, float), 2 * np.pi * np.arange(sides + 1) / sides
        o, seg = np.cos(th)[:, None] * X + np.sin(th)[:, None] * Y, np.diff(p, axis=0)
        nn, L = unit(np.stack([-seg[:, 1], seg[:, 0]], 1)), np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
        w, j = sides + 1, np.arange(sides)
        for i in range(len(seg)):
            ns = []
            for other in (i - 1, i + 1):
                m = nn[i]
                if 0 <= other < len(seg) and nn[i] @ nn[other] > np.cos(np.radians(hard)):
                    m = nn[i] + nn[other]
                ns.append(unit(m))
            V, N = [base + axis * p[q, 0] + o * p[q, 1] for q in (i, i + 1)], [axis * m[0] + o * m[1] for m in ns]
            if disc:
                uv = [np.array([u0, v0]) + np.stack([np.cos(th), np.sin(th)], 1) * (L[-1] - L[q]) / scale[0] for q in (i, i + 1)]
            else:
                uv = [np.stack([np.full(w, u0 + L[q] / scale[0]), v0 + th / (2 * np.pi) * scale[1]], 1) for q in (i, i + 1)]
            self.put(np.concatenate(V), np.concatenate(N), np.concatenate(uv), np.concatenate([np.stack([j, j + 1, j + w], 1), np.stack([j + 1, j + w + 1, j + w], 1)]))

    def strap(self, C, out, side, half, thick, u, v0, scale, bevel=0.12, closed=False, ends=None, caps=(True, True)) -> None:
        """A flat bar along C (n, 3) with bevelled edges. out: direction of its outer face, side: across it; half: half its width. ends = (u, v): the
        place on the picture for the cut ends. caps: which of the two ends are closed."""
        C = np.asarray(C, float)
        n, b, h = len(C), min(bevel, thick * 0.45, half * 0.45), thick / 2
        ring = np.array([(-half + b, h), (half - b, h), (half, h - b), (half, -h + b), (half - b, -h), (-half + b, -h), (-half, -h + b), (-half, h - b)])
        m, nx = len(ring), np.roll(ring, -1, 0)
        fn = -unit(np.stack([ring[:, 1] - nx[:, 1], nx[:, 0] - ring[:, 0]], 1))
        fn = np.where(((ring + nx) * fn).sum(1, keepdims=True) < 0, -fn, fn)
        per, j = np.r_[0, np.cumsum(np.linalg.norm(nx - ring, axis=1))], np.arange(n - 1) * 2
        at = lambda q: C + side * q[0] + out * q[1]  # noqa: E731
        for i in range(m):
            V = np.stack([at(ring[i]), at(nx[i])], 1).reshape(-1, 3)
            N = np.repeat(side * fn[i, 0] + out * fn[i, 1], 2, 0)
            uv = np.stack([np.repeat(u, 2), np.tile([v0 + per[i] / scale, v0 + per[i + 1] / scale], n)], 1)
            T = np.concatenate([np.stack([j, j + 1, j + 2], 1), np.stack([j + 1, j + 3, j + 2], 1)])
            self.put(V, N, uv, T if np.cross(V[1] - V[0], V[2] - V[0]) @ N[0] > 0 else T[:, ::-1])
        if closed:
            return
        for (e, q), c in zip(((0, 1), (n - 1, n - 2)), caps):
            if c:
                R, ax, k = np.array([C[e] + side[e] * r[0] + out[e] * r[1] for r in ring]), unit(C[e] - C[q]), np.arange(1, m - 1)
                T = np.stack([0 * k, k, k + 1], 1)
                uv = np.stack([np.full(m, u[e]), v0 + per[:-1] / scale], 1) if ends is None else np.array(ends) + ring[:, ::-1] / scale
                self.put(R, np.repeat(ax[None], m, 0), uv, T if np.cross(R[1] - R[0], R[3] - R[0]) @ ax > 0 else T[:, ::-1])

    def bar(self, C, up, ring, vs, u0, scale, caps=(True, True), soft_below=28.0, cut=None) -> None:
        """A profile along C (n, 3) with mitred corners and flat faces. ring (k, 2) = (across, up), counter-clockwise when one looks along the way it
        runs back at its start; vs (k,): where each of its k faces begins down the picture; scale: size of the picture. Bends below ``soft_below``
        degrees shade round. cut = (u, v): the place on the picture for the cut ends (a profile that is not convex is closed from its middle)."""
        C, up, ring = np.asarray(C, float), np.asarray(up, float), np.asarray(ring, float)
        d = unit(np.diff(C, axis=0))
        side = unit(np.cross(d, up))
        a, b = np.concatenate([side[:1], side]), np.concatenate([side, side[-1:]])
        M = 2 * (a + b) / ((a + b) ** 2).sum(1, keepdims=True)
        L, k, q = along(C) / scale + u0, len(ring), np.arange(len(d))
        soft = (a * b).sum(1, keepdims=True) > np.cos(np.radians(soft_below))
        W = C[:, None] + M[:, None] * ring[None, :, :1] + up * ring[None, :, 1:]
        area = 0.5 * np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])
        s0, s1 = np.where(soft[:-1], unit(M[:-1]), side), np.where(soft[1:], unit(M[1:]), side)
        for i in range(k):
            j, e = (i + 1) % k, ring[(i + 1) % k] - ring[i]
            w = np.linalg.norm(e)
            n = np.array([e[1], -e[0]]) / w * np.sign(area)
            P = np.stack([W[:-1, i], W[1:, i], W[1:, j], W[:-1, j]], 1).reshape(-1, 3)
            N = np.stack([s0, s1, s1, s0], 1).reshape(-1, 3) * n[0] + up * n[1]
            v = vs[i], vs[i] + w / scale
            uv = np.stack([np.stack([L[:-1], L[1:], L[1:], L[:-1]], 1), np.tile([v[0], v[0], v[1], v[1]], (len(d), 1))], 2).reshape(-1, 2)
            T = np.concatenate([np.stack([4 * q, 4 * q + 1, 4 * q + 2], 1), np.stack([4 * q, 4 * q + 2, 4 * q + 3], 1)])
            self.put(P, N, uv, T if np.cross(P[1] - P[0], P[2] - P[0]) @ N[0] > 0 else T[:, ::-1])
        tri = _fill(ring)
        for e, sg, c in ((0, -1, caps[0]), (len(C) - 1, 1, caps[1])):
            if c:
                R, ax = W[e], d[0 if e == 0 else -1] * sg
                at = np.array([L[e], vs[0]] if cut is None else cut)
                g = np.cross(R[tri[:, 1]] - R[tri[:, 0]], R[tri[:, 2]] - R[tri[:, 0]]).sum(0) @ ax
                self.put(R, np.repeat(ax[None], k, 0), at + ring / scale, tri if g > 0 else tri[:, ::-1])

    def bead(self, a, b, up, rng, radius, scale, v, around) -> None:
        """A weld laid by hand between a and b: a low, uneven bead, thicker where the welder waited."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        long = np.linalg.norm(b - a)
        n = max(5, int(long / (2.1 * radius)))
        P = a + (b - a) * np.linspace(0, 1, n)[:, None]
        P[1:-1] += rng.normal(0, 0.17 * radius, (n - 2, 3))
        R = radius * (1 + 0.28 * np.sin(np.arange(n) * 2.4 + rng.uniform(0, 6)) + rng.uniform(-0.12, 0.12, n))
        R[[0, -1]] *= 0.6
        self.tube(P, up, R, np.linspace(0, long / scale, n) + rng.uniform(0, 1), v, around, 6, (0.6, 0.6))


def _fill(ring) -> np.ndarray:
    """Triangles that close a simple outline (k, 2), concave ones too."""
    P, left, out = np.asarray(ring, float), list(range(len(ring))), []
    cross = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])  # noqa: E731
    turn = np.sign(sum(P[i][0] * P[(i + 1) % len(P)][1] - P[(i + 1) % len(P)][0] * P[i][1] for i in range(len(P))))
    while len(left) > 3:
        for q in range(len(left)):
            i, j, k = left[q - 1], left[q], left[(q + 1) % len(left)]
            if cross(P[i], P[j], P[k]) * turn <= 1e-12:
                continue
            if any(min(cross(P[i], P[j], P[o]) * turn, cross(P[j], P[k], P[o]) * turn, cross(P[k], P[i], P[o]) * turn) > 1e-12 for o in left if o not in (i, j, k)):
                continue
            out.append((i, j, k))
            left.pop(q)
            break
        else:
            break
    return np.array([*out, tuple(left[:3])], int)


__all__ = ["Solid", "along", "bend", "carry", "noise", "unit"]
