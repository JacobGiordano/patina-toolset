"""Smooth bodies from a coarse sketch.

    c = Cage()
    c.rows([[(0, -1, .5), (.5, -1, .5), (.8, -1, .3)], [...], ...], stuff="paint")     # lines of places, one after the other, like the ribs of a boat
    c.edge([(.8, -1, .3), (.8, 0, .32), (.8, 1, .3)], round=0.01)                      # a crisp edge along cage points
    body = sheet(c.mirrored("x"))

The sheet goes through the points of the sketch. Between them it lies like a stiff thin plate: what is flat stays flat, what turns is evenly round. Edges are curves that run
on through the sketch's corners, each with a small rounded shoulder; open borders get a hem that turns inwards, so the sheet looks as if it had thickness.
"""

from __future__ import annotations

import math

import numpy as np

from patina.shape import lines as L
from patina.shape.kept import kept
from patina.shape.net import Net, Part, ShapeError, cross2, dot, unit, welded

SHADE = 0.04                                             # how far the shading may be off between two corners, as a share of ``turn``: half a degree already shows in polish
CAR = 4.7                                                # the solver's numbers were found on things this large (metres over the corners); all others are scaled to it


class Cage:
    """The sketch: places and the faces between them."""

    def __init__(self):
        self.P: list = []                                # corners of each face, (k, 3)
        self.stuff: list[str] = []
        self.flat: list[bool] = []
        self.uv: list = []
        self.look: list = []                             # directions of the corners, from an original
        self.marks: list[tuple] = []                     # (line, kind, radius)

    def told(self) -> tuple:
        return self.P, self.stuff, self.flat, self.uv, self.look, self.marks

    def face(self, points, stuff: str = "", flat: bool = False, uv=None, look=None) -> Cage:
        """One face with three or more corners, counter-clockwise seen from outside. flat: it stays a plane also where the sheet runs on round beside it."""
        P = np.asarray(points, float)
        if P.ndim != 2 or P.shape[1] != 3 or len(P) < 3:
            raise ShapeError("face: give three or more places (x, y, z)")
        self.P.append(P)
        self.stuff.append(stuff)
        self.flat.append(flat)
        self.uv.append(None if uv is None else np.asarray(uv, float))
        self.look.append(None if look is None else np.asarray(look, float))
        return self

    def rows(self, rows, stuff: str | list = "", closed: bool = False, flip: bool = False, flat: bool = False) -> Cage:
        """Faces between lines of places, each with the same number of points. Seen from outside the lines run to the right and follow each other upwards; if it is the
        other way round, say flip=True. closed: each line runs back to its start (hulls, limbs). stuff: one, or one for each gap between two lines. Points of a line
        that fall together make triangles."""
        R = [np.asarray(r, float) for r in rows]
        if len(R) < 2 or len({len(r) for r in R}) != 1 or any(r.ndim != 2 or r.shape[1] != 3 for r in R):
            raise ShapeError(f"rows: at least two lines with the same number of places each; these have {[len(r) for r in R]}")
        s = [stuff] * (len(R) - 1) if isinstance(stuff, str) else list(stuff)
        if len(s) != len(R) - 1:
            raise ShapeError(f"rows: {len(R)} lines have {len(R) - 1} gaps between them, but {len(s)} stuffs are given")
        n = len(R[0])
        for a, b, m in zip(R, R[1:], s):
            for i in range(n if closed else n - 1):
                j = (i + 1) % n
                q = [a[i], a[j], b[j], b[i]]
                q = [p for k, p in enumerate(q) if np.linalg.norm(p - q[k - 1]) > 1e-9]
                if len(q) > 2:
                    self.face(q[::-1] if flip else q, m, flat)
        return self

    def cap(self, line, stuff: str = "", flip: bool = False, flat: bool = True) -> Cage:
        """Closes a ring of places with one face."""
        P = np.asarray(line, float)
        return self.face(P[::-1] if flip else P, stuff, flat)

    def edge(self, points, round: float | None = None) -> Cage:  # noqa: A002
        """The faces' edges along these cage points are crisp. round: radius of their rounding (None: the sheet's own)."""
        self.marks.append((np.asarray(points, float), 1, round))
        return self

    def soft(self, points) -> Cage:
        """The edges along these cage points stay smooth, however much the faces turn there."""
        self.marks.append((np.asarray(points, float), 0, None))
        return self

    def mirrored(self, axis: str = "x", at: float = 0.0) -> Cage:
        """The sketch and its mirror image. Points on the mirror are shared, and the sheet runs across it without a seam."""
        i = "xyz".index(axis)
        m = np.ones(3)
        m[i] = -1
        o = np.zeros(3)
        o[i] = 2 * at
        out = Cage()
        for k in range(len(self.P)):
            out.face(self.P[k], self.stuff[k], self.flat[k], self.uv[k], self.look[k])
            uv, look = self.uv[k], self.look[k]
            out.face((self.P[k] * m + o)[::-1], self.stuff[k], self.flat[k], None if uv is None else uv[::-1], None if look is None else (look * m)[::-1])
        for P, kind, r in self.marks:
            out.marks += [(P, kind, r), (P * m + o, kind, r)]
        return out

    def where(self, test, stuff: str | None = None) -> Cage:
        """Changes the stuff of the faces for whose middles test(places) says True; without a stuff only these faces stay."""
        ok = np.asarray(test(np.array([p.mean(0) for p in self.P])), bool)
        if stuff is not None:
            self.stuff = [stuff if o else s for o, s in zip(ok, self.stuff)]
            return self
        out = Cage()
        for k in np.flatnonzero(ok):
            out.face(self.P[k], self.stuff[k], self.flat[k], self.uv[k], self.look[k])
        out.marks = list(self.marks)
        return out

    @classmethod
    def of(cls, part: Part) -> Cage:
        """An original's mesh as a sketch. Its own shading says where it has edges: where its corners' directions break, the new sheet has an edge too."""
        c = cls()
        for n in part.nets:
            for t in n.T:
                c.P.append(n.P[t])
                c.stuff.append(n.stuff)
                c.flat.append(False)
                c.uv.append(None if n.UV is None else n.UV[t])
                c.look.append(n.N[t])
        return c

    @property
    def points(self) -> np.ndarray:
        """All places of the sketch, each once."""
        P = np.concatenate(self.P)
        return P[np.unique(welded(P, 1e-5 * max(float(np.linalg.norm(np.ptp(P, axis=0))), 1e-6)), return_index=True)[1]]


class _Lines:
    """The edges of a sketch, and where they came to lie: enough to find a line of the sketch on the finished sheet."""

    def __init__(self, p, E, inner, x=None, de=None, k: float = 1.0, lo=0.0):
        self.p, self.E, self.inner, self.x, self.de, self.k, self.lo = p, E, inner, x, de, k, lo
        self._next = None

    def arrays(self) -> dict:
        return {"p": self.p, "E": self.E, "inner": np.array(sorted(self.inner), int).reshape(-1, 2), "x": self.x, "de": np.concatenate(self.de), "ends": np.cumsum([len(d) for d in self.de]),
                "k": np.array(self.k), "lo": self.lo}

    @classmethod
    def of(cls, d: dict) -> _Lines:
        return cls(d["p"], d["E"], {tuple(x) for x in d["inner"].tolist()}, d["x"], np.split(d["de"], d["ends"][:-1]), float(d["k"]), d["lo"])

    def path(self, a: int, b: int) -> list[int]:
        """The edges from one cage point to another, the straightest way."""
        import heapq

        if self._next is None:
            self._next = [[] for _ in range(len(self.p))]
            for e, (i, j) in enumerate(self.E.tolist()):
                w = float(np.linalg.norm(self.p[i] - self.p[j])) * (1.6 if (i, j) in self.inner else 1.0)
                self._next[i].append((j, e, w))
                self._next[j].append((i, e, w))
        if a == b:
            return []
        q = unit(self.p[b] - self.p[a])
        best, back, heap = {a: 0.0}, {}, [(0.0, a)]
        while heap:
            c, u = heapq.heappop(heap)
            if u == b:
                break
            if c > best[u]:
                continue
            for v, e, w in self._next[u]:
                x = self.p[v] - self.p[a]
                c2 = c + w + 2.0 * float(np.linalg.norm(x - (x @ q) * q)) * w
                if c2 < best.get(v, 1e18):
                    best[v], back[v] = c2, (u, e)
                    heapq.heappush(heap, (c2, v))
        if b not in back:
            raise ShapeError("no edges of the cage lead from one of these points to the other")
        out = []
        while b != a:
            b, e = back[b]
            out.append(e)
        return out[::-1]


class _Skin:
    """The sketch as triangles, its edges as curves, and the fine smooth net between them. All in the solver's own scale."""

    def __init__(self, c: Cage, sharp: float, corner: float, loose: float, fine: float, round_: float):
        if not c.P:
            raise ShapeError("sheet: the cage has no faces")
        A = np.concatenate(c.P)
        self.lo = A.min(0)
        self.k = CAR / max(float(np.linalg.norm(A.max(0) - self.lo)), 1e-9)                          # metres here = metres there * k
        self.h, self.corner, self.sharp, self.loose, self.round = 0.016 / fine, corner, sharp, loose, round_
        P = (A - self.lo) * self.k
        w = welded(P, 1e-4)
        first = np.unique(w, return_index=True)[1]
        self.p, V, own, look, uv, inner = P[first], [], [], [], [], []
        at = 0
        for i, f in enumerate(c.P):
            v = w[at:at + len(f)]
            T = self._triangles(P[at:at + len(f)])
            inside = {tuple(sorted((v[a], v[b]))) for t in T for a, b in zip(t, np.roll(t, -1)) if (abs(a - b) not in (1, len(f) - 1))}
            for t in T:
                if len({v[j] for j in t}) == 3:
                    V.append(v[t])
                    own.append(i)
                    look.append(None if c.look[i] is None else c.look[i][t])
                    uv.append(None if c.uv[i] is None else c.uv[i][t])
                    inner.append(inside)
            at += len(f)
        V = np.array(V, int).reshape(-1, 3)
        a, b, d = (self.p[V[:, i]] for i in range(3))
        ok = np.linalg.norm(np.cross(b - a, d - a), axis=1) > 1e-8
        _, u = np.unique(np.sort(V, 1), axis=0, return_index=True)                                    # the same triangle twice counts once
        ok &= np.isin(np.arange(len(V)), u)
        keep = np.flatnonzero(ok)
        self.V, self.own, self.look, self.uv = V[ok], np.array(own)[ok], [look[i] for i in keep], [uv[i] for i in keep]
        if not len(self.V):
            raise ShapeError("sheet: the cage has no face with an area")
        self.inner = set().union(*[inner[i] for i in keep]) if len(keep) else set()
        self.nt, self.nv, self.stuff, self.flatt = len(self.V), len(self.p), [c.stuff[i] for i in self.own], np.array([c.flat[i] for i in self.own])
        a, b, d = (self.p[self.V[:, i]] for i in range(3))
        self.fn = unit(np.cross(b - a, d - a))
        side = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(d - b, axis=1), np.linalg.norm(a - d, axis=1)])
        self.alt = np.linalg.norm(np.cross(b - a, d - a), axis=1) / side.max(0)
        self.edges(c)
        self.curves()
        self.ridges()
        self.dense()
        self.solve()

    @staticmethod
    def _triangles(P: np.ndarray) -> list:
        n = len(P)
        if n == 3:
            return [np.array([0, 1, 2])]
        if n == 4:
            f = lambda i, j, k: np.cross(P[j] - P[i], P[k] - P[i])  # noqa: E731
            one, two = [(0, 1, 2), (0, 2, 3)], [(0, 1, 3), (1, 2, 3)]
            q = [min(dot(unit(f(*t[0])), unit(f(*t[1]))), 1.0) if min(np.linalg.norm(f(*x)) for x in t) > 1e-12 else -2 for t in (one, two)]
            short = np.linalg.norm(P[0] - P[2]) <= np.linalg.norm(P[1] - P[3])
            best = one if (q[0] > q[1] + 0.02 or (abs(q[0] - q[1]) <= 0.02 and short)) else two
            return [np.array(t) for t in best]
        o = P - P.mean(0)
        z = unit(np.cross(o, np.roll(o, -1, 0)).sum(0))
        x = unit(o[0] - (o[0] @ z) * z)
        X = np.stack([o @ x, o @ np.cross(z, x)], 1)
        return list(L.fill(X)[1])

    # ---------------------------------------------------------- edges

    def edges(self, c: Cage) -> None:
        """kind: 0 smooth, 1 crisp, 2 open border"""
        E: dict = {}
        self.te, self.ts, self.L = np.zeros((self.nt, 3), int), np.zeros((self.nt, 3), bool), []       # side i of a triangle runs from corner i to i + 1; ts: the same way as the edge
        for t in range(self.nt):
            for i in range(3):
                a, b = int(self.V[t, i]), int(self.V[t, (i + 1) % 3])
                e = E.setdefault((min(a, b), max(a, b)), len(E))
                self.te[t, i], self.ts[t, i] = e, a < b
                if e == len(self.L):
                    self.L.append([])
                self.L[e].append((t, i))
        self.E = np.array(list(E))
        self.ne, self.kind, self.er = len(self.L), np.zeros(len(self.L), int), np.full(len(self.L), self.round)
        lim = math.cos(math.radians(self.sharp))
        for e, l in enumerate(self.L):  # noqa: E741
            if len(l) == 1:
                self.kind[e] = 2
            elif len(l) > 2:
                self.kind[e] = 1
            elif tuple(self.E[e]) in self.inner:
                continue
            else:
                (t, i), (u, j) = l
                d = float(self.fn[t] @ self.fn[u])
                if self.look[t] is not None and self.look[u] is not None:                             # an original: where its shading breaks
                    n = [self.look[t][i], self.look[t][(i + 1) % 3]], [self.look[u][(j + 1) % 3], self.look[u][j]]
                    n = [[unit(x) for x in q] for q in n]
                    broken = n[0][0] @ n[1][0] < 0.985 or n[0][1] @ n[1][1] < 0.985
                    self.kind[e] = int((broken and d < 0.998) or d < math.cos(math.radians(max(self.sharp, 62.0))))
                else:
                    self.kind[e] = int(d < lim)
        from scipy.spatial import cKDTree

        ways = _Lines(self.p, self.E, self.inner)
        tree = cKDTree(self.p)
        for line, kind, r in c.marks:
            X = (line - self.lo) * self.k
            d, i = tree.query(X)
            if d.max() > 0.004:
                j = int(d.argmax())
                raise ShapeError(f"edge: {np.round(line[j], 4).tolist()} is no point of the cage; the nearest one is {np.round(self.p[i[j]] / self.k + self.lo, 4).tolist()}")
            for a, b in zip(i, i[1:]):
                for e in ways.path(int(a), int(b)):
                    if self.kind[e] != 2:
                        self.kind[e] = kind
                    if r is not None:
                        self.er[e] = r * self.k
        self.len = np.linalg.norm(self.p[self.E[:, 1]] - self.p[self.E[:, 0]], axis=1)
        self.d = unit(self.p[self.E[:, 1]] - self.p[self.E[:, 0]])

    def _through(self, which, limit: float, weight=None):
        """A direction for each end of each edge in ``which``: edges that meet nearly straight run through each other. NaN where an edge simply ends."""
        T, inc = np.full((self.ne, 2, 3), np.nan), {}
        for e in which:
            for k in (0, 1):
                inc.setdefault(int(self.E[e, k]), []).append((int(e), k, self.d[e] if k == 0 else -self.d[e]))
        for l in inc.values():  # noqa: E741
            pairs = []
            for i in range(len(l)):
                for j in range(i):
                    s = -float(l[i][2] @ l[j][2])
                    if s > limit:
                        pairs.append((s - (0.15 * abs(math.log(weight[l[i][0]] / weight[l[j][0]])) if weight is not None else 0), i, j))
            used = set()
            for _, i, j in sorted(pairs, reverse=True):
                if i in used or j in used:
                    continue
                used |= {i, j}
                (a, ka, da), (b, kb, db) = l[i], l[j]
                t = unit(-da * self.len[a] ** 2 + db * self.len[b] ** 2)
                T[b, kb], T[a, ka] = (t if kb == 0 else -t), (-t if ka == 0 else t)
        return T

    def curves(self) -> None:
        on = np.flatnonzero(self.kind)
        T = self._through(on, math.cos(math.radians(self.corner)))
        self.tan = np.zeros((self.ne, 2, 3))
        self._ends(on, T)
        self.isf = np.zeros(self.nv, bool)
        self.isf[self.E[on].ravel()] = True

    def _ends(self, which, T) -> None:
        for e in which:
            x, y, u = T[e, 0], T[e, 1], self.d[e]
            nx, ny = np.isnan(x[0]), np.isnan(y[0])
            if nx and ny:
                x = y = u
            elif nx:
                x = unit(2 * (u @ y) * u - y)
            elif ny:
                y = unit(2 * (u @ x) * u - x)
            self.tan[e] = x, y

    def ridges(self, fold: float = 6.0) -> None:
        """Smooth edges that carry a turn are lines as well, and the sheet is held to them; else it would sag between two corners."""
        self.ridge, a = np.zeros(self.ne, bool), np.full(self.ne, 1e-3)
        for e, l in enumerate(self.L):  # noqa: E741
            if self.kind[e] == 0 and len(l) == 2 and tuple(self.E[e]) not in self.inner:
                a[e] = max(1e-3, math.degrees(math.acos(float(np.clip(self.fn[l[0][0]] @ self.fn[l[1][0]], -1, 1)))))
                self.ridge[e] = a[e] > fold
        on = np.flatnonzero(self.ridge)
        T = self._through(on, math.cos(math.radians(self.corner)), a)
        for e in on:                                     # an edge that nobody continues is no line, unless it runs from border to border
            if np.isnan(T[e, :, 0]).all():
                self.ridge[e] = self.isf[self.E[e]].all()
        self._ends(on, T)

    def curve(self, e: int, t) -> np.ndarray:
        a, b, n = self.p[self.E[e, 0]], self.p[self.E[e, 1]], self.len[e]
        t = np.asarray(t, float)[:, None]
        return (2 * t**3 - 3 * t**2 + 1) * a + (t**3 - 2 * t**2 + t) * n * self.tan[e, 0] + (3 * t**2 - 2 * t**3) * b + (t**3 - t**2) * n * self.tan[e, 1]

    # ---------------------------------------------------------- the fine net

    def dense(self) -> None:
        X, tgt, fixed, n = [self.p], [self.p], [np.ones(self.nv, bool)], self.nv
        fine = np.maximum(np.minimum(self.h, np.maximum(self.alt / 2.5, 0.004)), self.alt / 15 * self.h / 0.016)          # wide faces do with a coarser net
        es = np.full(self.ne, np.inf)
        for i in range(3):
            np.minimum.at(es, self.te[:, i], fine)
        dn = np.clip(np.ceil(self.len / np.maximum(es, self.h)), 3, 60).astype(int)
        self.de, self.on = [], []
        for e in range(self.ne):
            t = np.arange(1, dn[e]) / dn[e]
            q = self.p[self.E[e, 0]] * (1 - t)[:, None] + self.p[self.E[e, 1]] * t[:, None]
            f = self.kind[e] > 0
            X.append(q)
            tgt.append(self.curve(e, t) if f or self.ridge[e] else q)
            if self.ridge[e] and not f:
                self.on += [(n + i, self.len[e]) for i in range(len(t))]
            fixed.append(np.full(len(t), f))
            self.de.append(np.r_[self.E[e, 0], np.arange(n, n + len(t)), self.E[e, 1]])
            n += len(t)
        self.sub, G, own = [], [], []
        for t in range(self.nt):
            a, b, c = self.p[self.V[t]]
            l = np.linalg.norm([b - a, c - b, a - c], axis=1)  # noqa: E741
            ar = np.linalg.norm(np.cross(b - a, c - a))
            high, step = ar / l.max(), fine[t]
            ids, Bc = [], []
            for i in range(3):
                q = self.de[self.te[t, i]]
                q = q if self.ts[t, i] else q[::-1]
                w = np.linspace(0, 1, len(q))
                b3 = np.zeros((len(q), 3))
                b3[:, i], b3[:, (i + 1) % 3] = 1 - w, w
                ids.append(q[:-1])
                Bc.append(b3[:-1])
            ex = unit(b - a)
            ey = unit(np.cross(np.cross(b - a, c - a), b - a))
            T2 = np.array([[0, 0], [(b - a) @ ex, 0], [(c - a) @ ex, (c - a) @ ey]])
            lo, hi = T2.min(0), T2.max(0)
            r3 = step * 0.866
            g = [np.stack([x := np.arange(lo[0] + step * (0.25 + 0.5 * (j % 2)), hi[0], step), np.full(len(x), y)], 1) for j, y in enumerate(np.arange(lo[1] + r3 * 0.7, hi[1], r3))]
            inn = np.zeros((0, 3))
            if g:
                g = np.concatenate(g)
                A = np.linalg.inv(np.concatenate([T2.T, np.ones((1, 3))]))
                w = np.concatenate([g, np.ones((len(g), 1))], 1) @ A.T
                inn = w[(w * (ar / np.array([l[1], l[2], l[0]]))).min(1) > step * 0.55]
            ids = np.concatenate([*ids, np.arange(n, n + len(inn))])
            Bc = np.concatenate([*Bc, inn])
            n += len(inn)
            X.append(inn @ np.stack([a, b, c]))
            tgt.append(X[-1])
            fixed.append(np.zeros(len(inn), bool))
            nb = len(ids) - len(inn)
            Q = Bc @ np.array([[0, 0], [1.0, 0], [0.5, 0.5]]) * l.max() if high <= max(0.0004, 0.001 * l.max()) else Bc @ T2          # needles are stretched for this step
            F = L.net_of(Q, [(i, (i + 1) % nb) for i in range(nb)])
            q = Bc @ T2
            F = F[np.abs(cross2(q[F[:, 1]] - q[F[:, 0]], q[F[:, 2]] - q[F[:, 0]])) > 1e-12]
            self.sub.append((ids, Bc, F, q, T2))
            G.append(ids[F])
            own.append(np.full(len(F), t))
        self.X, self.tgt, self.fix, self.G, self.go = np.concatenate(X), np.concatenate(tgt), np.concatenate(fixed), np.concatenate(G), np.concatenate(own)

    def _hold_flat(self) -> np.ndarray:
        """Points of flat faces keep to their plane and only follow the rounded borders sideways."""
        from scipy.sparse import coo_matrix, diags

        n = len(self.X)
        flat = np.zeros(n, bool)
        if not self.flatt.any():
            return flat
        G = self.G[self.flatt[self.go]]
        flat[np.unique(G)] = True
        a = np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]])
        w = 1 / np.maximum(np.linalg.norm(self.X[a[:, 0]] - self.X[a[:, 1]], axis=1), 1e-5)
        W = coo_matrix((np.r_[w, w], (np.r_[a[:, 0], a[:, 1]], np.r_[a[:, 1], a[:, 0]])), shape=(n, n)).tocsr()
        M = (diags(np.asarray(W.sum(1)).ravel()) - W).tocsr()
        hold = self.fix.copy()
        hold[:self.nv] = True
        i, j, D = np.flatnonzero(flat & ~hold), np.flatnonzero(flat & hold), self.tgt - self.X
        if len(i):
            D[i] = _solver(self.X[i])(M[i][:, i], -(M[i][:, j] @ D[j]))
        self.tgt[i], self.fix[flat] = self.X[i] + D[i], True
        return flat

    def solve(self) -> None:
        """The stiff thin plate through all points. Wide faces are stiffer than narrow ones, so the turn goes where the sketch is narrow."""
        from scipy.sparse import coo_matrix, diags

        X, G = self.X, self.G
        n = len(X)
        I, J, W, A, S, C = [], [], [], np.zeros(n), np.zeros(n), np.zeros(n)  # noqa: E741
        st = np.clip(self.alt[self.go], 0.004, 0.35)
        for i in range(3):
            a, b, c = G[:, i], G[:, (i + 1) % 3], G[:, (i + 2) % 3]
            u, v = X[b] - X[a], X[c] - X[a]
            ar = np.linalg.norm(np.cross(u, v), axis=1)
            ct = np.clip(dot(u, v) / np.maximum(ar, 1e-12), -20, 20) / 2
            I += [b, c]
            J += [c, b]
            W += [ct, ct]
            np.add.at(A, a, ar / 6)
            np.add.at(S, a, st * ar)
            np.add.at(C, a, ar)
        I, J, W = map(np.concatenate, (I, J, W))  # noqa: E741
        M = coo_matrix((W, (I, J)), shape=(n, n)).tocsr()
        M = diags(np.asarray(M.sum(1)).ravel()) - M
        used = C > 0
        S = np.where(used, S / np.maximum(C, 1e-15), 0.004)
        near = coo_matrix((np.ones(len(I)), (I, J)), shape=(n, n)).tocsr()
        near.data[:] = 1
        k = 1 / np.maximum(np.asarray(near.sum(1)).ravel(), 1)
        for _ in range(6):                               # the stiffness changes softly
            S = np.exp(0.5 * np.log(S) + 0.5 * k * (near @ np.log(S)))
        crisp = self.fix.copy()
        crisp[:self.nv] = self.isf
        flat = self._hold_flat()
        row = ~crisp                                     # it bends everywhere but across edges and borders
        Q = diags(np.where(row & used, S / np.maximum(A, 1e-12), 0))
        H = (M.T @ Q @ M).tocsr()
        x, free = self.tgt.copy(), ~self.fix
        soft = np.flatnonzero(used[:self.nv] & ~self.isf & ~flat[:self.nv]) if self.loose > 0 else np.zeros(0, int)
        free[soft] = True
        free &= used
        le, ce = np.zeros(n), np.zeros(n)
        for j in (0, 1):
            np.add.at(le, self.E[:, j], self.len)
            np.add.at(ce, self.E[:, j], 1)
        le = np.where(ce > 0, le / np.maximum(ce, 1), 0.05)
        held, lim = soft, np.full(n, self.loose)
        lim[self.nv:] *= 1.6
        if self.on:
            o = np.array([a for a, _ in self.on])
            o, l = o[~self.fix[o]], np.array([b for _, b in self.on])[~self.fix[o]]  # noqa: E741
            le[o] = l
            held = np.concatenate([soft, o])
            lim[o] = max(self.loose * 1.6, 1e-3)
        i, j = np.flatnonzero(free), np.flatnonzero(~free)
        if len(i):
            r0 = -(H[i][:, j] @ x[j])
            Hi = (H[i][:, i] + diags(np.full(len(i), 1e-9 * S.max()))).tocsc()
            pin = np.zeros(n)
            pin[held] = 30 * S[held] / np.maximum(le[held], 0.01) ** 2
            pin[self.nv:] *= 0.3
            solved = _solver(X[i])
            for _ in range(7 if len(held) else 1):       # weak pins first, stronger ones where a point strays too far
                x[i] = solved(Hi + diags(pin[i]), r0 + pin[i][:, None] * self.tgt[i])
                if not len(held):
                    break
                far = np.linalg.norm(x[held] - self.tgt[held], axis=1) / lim[held]
                if far.max() < 1.15:
                    break
                pin[held] *= np.where(far > 0.8, np.clip((far / 0.85) ** 1.6, 1, 60), 1)
        el, cap = self.len[self.te].max(1), np.zeros(n)  # nothing may shoot out far from the sketch
        for q in range(3):
            np.maximum.at(cap, G[:, q], el[self.go])
        cap = np.maximum(0.6 * cap, 0.045)
        d = np.linalg.norm(x - self.tgt, axis=1)
        m = (d > cap) & ~self.fix
        x[m] = self.tgt[m] + (x[m] - self.tgt[m]) * (cap[m] / np.maximum(d[m], 1e-9))[:, None]
        self.shot = int(m.sum())
        self.x = x
        self._normals()

    def _normals(self) -> None:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        G, x, n = self.G, self.x, len(self.x)
        m = len(G)
        f = unit(np.cross(x[G[:, 1]] - x[G[:, 0]], x[G[:, 2]] - x[G[:, 0]]))
        a, b = G.ravel(), np.roll(G, -1, 1).ravel()
        key = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
        cut = [np.minimum(q[:-1], q[1:]).astype(np.int64) * n + np.maximum(q[:-1], q[1:]) for q in (self.de[e] for e in np.flatnonzero(self.kind))]
        cut = np.concatenate(cut) if cut else np.zeros(0, np.int64)
        o = np.argsort(key, kind="stable")
        w = np.flatnonzero((key[o][1:] == key[o][:-1]) & ~np.isin(key[o][1:], cut))
        p, q = o[w], o[w + 1]
        nxt = lambda e: e - e % 3 + (e % 3 + 1) % 3  # noqa: E731
        same = a[p] == a[q]
        I, J = np.r_[p, nxt(p)], np.r_[np.where(same, q, nxt(q)), np.where(same, nxt(q), q)]  # noqa: E741
        lab = connected_components(coo_matrix((np.ones(len(I)), (I, J)), shape=(3 * m, 3 * m)), directed=False)[1]
        u, v = x[np.roll(G, -1, 1)] - x[G], x[np.roll(G, -2, 1)] - x[G]                               # weights that are exact on a ball, however uneven its triangles
        w = (np.linalg.norm(np.cross(u, v), axis=2) / np.maximum((u**2).sum(2) * (v**2).sum(2), 1e-30)).ravel()
        n, place = unit(np.stack([np.bincount(lab, w * np.repeat(f[:, z], 3)) for z in range(3)], 1)), np.zeros((lab.max() + 1, 3))
        place[lab] = x[a]
        n = _calm(place, n, lab.reshape(m, 3))
        if self.flatt.any():                             # a face that stays flat is shaded flat up to its border, and the sheet beside it arrives in its direction
            on, k = np.repeat(self.flatt[self.go], 3), np.repeat(f, 3, 0)
            q = np.stack([np.bincount(lab[on], k[on, z], len(n)) for z in range(3)], 1)
            size, many = np.linalg.norm(q, axis=1), np.bincount(lab[on], minlength=len(n))
            q = unit(q)
            ok = (many > 0) & (size > 0.9995 * many) & (dot(q, n) > math.cos(math.radians(40)))
            n[ok] = q[ok]
        N = n[lab].reshape(m, 3, 3)
        self.nor, at = [], 0
        for ids, _, F, _, _ in self.sub:
            no = np.zeros((len(ids), 3))
            no[F.ravel()] = N[at:at + len(F)].reshape(-1, 3)
            self.nor.append(no)
            at += len(F)

    def sample(self, t: int, bc) -> tuple[np.ndarray, np.ndarray]:
        """Place and direction of the smooth sheet at places bc (k, 3) of triangle t."""
        ids, _, F, q, T2 = self.sub[t]
        p = np.asarray(bc) @ T2
        f, w = _within(p, q, F)
        return (self.x[ids[F[f]]] * w[..., None]).sum(1), unit((self.nor[t][F[f]] * w[..., None]).sum(1))


def _calm(P: np.ndarray, N: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Directions N of the places P (triangles T; places on a crisp edge once for each side), corrected with a small curved patch laid through all places at most two steps
    away. Averages of flat faces are off by up to a degree where the net is uneven, and at borders by half a face, and polish shows it."""
    from scipy.sparse import coo_matrix

    n = len(P)
    i, j = np.concatenate([T, T[:, [1, 2, 0]]]).ravel(), np.concatenate([T[:, [1, 2, 0]], T]).ravel()
    A = coo_matrix((np.ones(len(i), np.float32), (i, j)), shape=(n, n)).tocsr()
    A = (A + A @ A).tocoo()
    ok = A.row != A.col
    i, j = A.row[ok], A.col[ok]
    e = unit(np.cross(N, np.where(np.abs(N[:, :1]) < 0.7, [[1.0, 0, 0]], [[0, 1.0, 0]])))
    g, d = np.cross(N, e), P[j] - P[i]
    r2 = (d**2).sum(1)
    h = np.sqrt(np.bincount(i, r2, n) / np.maximum(np.bincount(i, minlength=n), 1))                   # everything in units of the neighbourhood's own size
    d, w = d / np.maximum(h[i], 1e-12)[:, None], np.exp(-2 * r2 / np.maximum(h[i], 1e-12) ** 2) * (dot(N[i], N[j]) > 0.5)
    x, y, z = dot(d, e[i]), dot(d, g[i]), dot(d, N[i])
    F = np.stack([x, y, x * x, x * y, y * y], 1)
    M, b = np.zeros((n, 5, 5)), np.zeros((n, 5))
    for p in range(5):
        b[:, p] = np.bincount(i, w * F[:, p] * z, n)
        for q in range(p, 5):
            M[:, p, q] = M[:, q, p] = np.bincount(i, w * F[:, p] * F[:, q], n)
    M[:, range(5), range(5)] += 1e-4 * np.maximum(np.trace(M, axis1=1, axis2=2), 1e-9)[:, None] / 5
    s = np.linalg.solve(M, b[..., None])[..., 0]
    out = unit(N - s[:, :1] * e - s[:, 1:2] * g)
    good = (np.bincount(i, w > 0, n) >= 5) & (dot(out, N) > math.cos(math.radians(12)))
    return np.where(good[:, None], out, N)


def _solver(X: np.ndarray):
    """solve(M, right side) for symmetric positive matrices whose unknowns lie at the places X and only know their neighbours. The unknowns are put in order by halving the
    places again and again, the dividing line last: on nets of 80,000 places that is twenty times as fast as the library's own order."""
    from scipy.sparse.linalg import splu

    order: list = []

    def halve(G, I, side) -> None:
        x = X[I, int(np.ptp(X[I], axis=0).argmax())] if len(I) else np.zeros(0)                       # along the longest side
        a = x <= np.median(x) if len(I) > 200 else np.ones(len(I), bool)
        if a.all():
            order.append(I)
            return
        A, B = I[a], I[~a]
        side[B] = True
        own = G[A]
        line = np.asarray(own @ side) > 0                # those of the first half that touch the second
        side[B] = False
        halve(G, A[~line], side)
        halve(G, B, side)
        order.append(A[line])

    def solve(M, b):
        if not order:
            G = M.tocsr().copy()
            G.data[:] = 1
            halve(G, np.arange(len(X)), np.zeros(len(X)))
            order[:] = [np.concatenate(order)]
        o, out = order[0], np.empty_like(b)
        out[o] = splu(M.tocsr()[o][:, o].tocsc(), permc_spec="NATURAL", diag_pivot_thresh=0.0, options={"SymmetricMode": True}).solve(b[o])
        return out

    return solve


def _within(p, q, F):
    """The triangle of a flat net each point lies in, and its shares."""
    a = q[F]
    u, v, o = a[:, 1] - a[:, 0], a[:, 2] - a[:, 0], a[:, 0]
    det = cross2(u, v)
    u, v = u / det[:, None], v / det[:, None]            # the shares are flat functions of the place
    cu, cv = cross2(o, v), cross2(u, o)
    f, w = np.zeros(len(p), int), np.zeros((len(p), 3))
    for i in range(0, len(p), 512):
        r = p[i:i + 512]
        w1 = r[:, :1] * v[:, 1] - r[:, 1:] * v[:, 0] - cu
        w2 = r[:, 1:] * u[:, 0] - r[:, :1] * u[:, 1] - cv
        j = np.minimum(np.minimum(w1, w2), 1 - w1 - w2).argmax(1)
        k = np.arange(len(j))
        f[i:i + 512], w[i:i + 512, 1], w[i:i + 512, 2] = j, w1[k, j], w2[k, j]
    w[:, 0] = 1 - w[:, 1] - w[:, 2]
    w = np.clip(w, 0, 1)
    return f, w / w.sum(1, keepdims=True)


class _Final:
    """The net that is shown: few triangles where the sheet is flat, more where it is round, a rounded shoulder along each edge, a hem along each border."""

    def __init__(self, k: _Skin, tol: float, turn: float, hem: float):
        self.k, self.tol, self.turn, self.hem = k, tol, math.radians(turn), hem
        self.out: dict = {}
        self.missing = []
        self._classes()
        self._steps()
        self._build()

    def _classes(self) -> None:
        k = self.k
        self.F, self.r = np.zeros(k.ne, int), np.zeros(k.ne)
        for e, l in enumerate(k.L):  # noqa: E741
            low = min(k.alt[t] for t, _ in l)
            if len(l) == 1 and self.hem > 0:
                self.F[e], self.r[e] = 2, min(max(k.er[e], 1e-4), 0.25 * low, self.hem)
            elif len(l) == 2 and k.kind[e] == 1 and k.er[e] > 0 and k.fn[l[0][0]] @ k.fn[l[1][0]] < math.cos(math.radians(9)):
                self.F[e], self.r[e] = 1, min(k.er[e], 0.3 * low)
        R = [float(np.max(self.r[self.F == f], initial=0)) for f in (1, 2)]
        turn = max([math.degrees(math.acos(float(np.clip(k.fn[l[0][0]] @ k.fn[l[1][0]], -1, 1)))) for e, l in enumerate(k.L) if self.F[e] == 1], default=0)
        self.m = max(1, math.ceil(L.steps(R[0] / k.k, turn, 1) / 2), math.ceil(L.steps(R[1] / k.k, 90, 2) / 2))       # rows on each half of a shoulder
        self.m = min(self.m, 5)
        self.cv = np.zeros(k.nv, bool)
        self.cv[k.E[self.F > 0].ravel()] = True
        near = [[] for _ in range(k.nv)]
        for e in np.flatnonzero(self.F):
            for v in k.E[e]:
                near[v].append(self.r[e])
        self.dl, num = np.zeros((k.ne, 2)), np.zeros((k.ne, 2))                                      # where a plain edge starts beside a shoulder
        for t in range(k.nt):
            for i in range(3):
                e, b, v = k.te[t, i], k.te[t, (i + 2) % 3], k.V[t, i]
                x, y = k.p[k.V[t, (i + 1) % 3]] - k.p[v], k.p[k.V[t, (i + 2) % 3]] - k.p[v]
                sn = max(float(np.linalg.norm(np.cross(unit(x), unit(y)))), 0.15)
                for a, c in ((e, b), (b, e)):
                    if self.F[a] == 0 and self.F[c] > 0:
                        j = int(k.E[a, 1] == v)
                        self.dl[a, j] += self.r[c] / sn
                        num[a, j] += 1
        for e in np.flatnonzero(self.F == 0):
            for j in (0, 1):
                v = k.E[e, j]
                if not self.cv[v]:
                    continue
                m = float(np.mean(near[v]))
                d = self.dl[e, j] / num[e, j] if num[e, j] else m
                if not num[e, j]:                        # no shoulder right beside it: as far from the nearest one as the others are
                    u = unit(k.p[k.E[e, 1 - j]] - k.p[v])
                    for c in [c for c in self._at(v) if self.F[c] > 0]:
                        w = unit(k.p[k.E[c, 0] if k.E[c, 1] == v else k.E[c, 1]] - k.p[v])
                        if u @ w > 0:
                            d = max(d, self.r[c] / max(float(np.linalg.norm(np.cross(u, w))), 0.3))
                self.dl[e, j] = min(float(np.clip(d, 0.5 * m, 3 * m)), 0.3 * k.len[e])

    def _at(self, v: int) -> list[int]:
        if not hasattr(self, "_edges_at"):
            self._edges_at = [[] for _ in range(self.k.nv)]
            for e, (a, b) in enumerate(self.k.E.tolist()):
                self._edges_at[a].append(e)
                self._edges_at[b].append(e)
        return self._edges_at[v]

    def _steps(self) -> None:
        """How many pieces each edge needs."""
        k, self.par = self.k, []
        for e in range(k.ne):
            X = k.x[k.de[e]]
            u = np.linspace(0, 1, len(X))
            turn, look = 0.0, []
            for t, i in k.L[e]:
                w, q = np.zeros((len(X), 3)), u if k.ts[t, i] else 1 - u
                w[:, i], w[:, (i + 1) % 3] = 1 - q, q
                N = k.sample(t, w)[1]
                turn = max(turn, float(np.arccos(np.clip(dot(N[1:], N[:-1]), -1, 1)).sum()))
                look.append(N)
            for n in range(1, 41):
                q = np.linspace(0, 1, n + 1)
                c = _lerp(q, u, X)
                if np.linalg.norm(_lerp(u, q, c) - X, axis=1).max() <= self.tol and turn / n <= self.turn and all(
                        dot(unit(_lerp(u, q, _lerp(q, u, N))), N)[1:-1].min(initial=1) >= math.cos(self.turn * SHADE * 1.5) for N in look):
                    break
            if self.F[e]:
                self.par.append(np.linspace(0, 1, n + 1))
            else:
                a, b = self.dl[e] / k.len[e]
                q = np.linspace(a, 1 - b, n + 1)
                self.par.append(np.r_[[0.0] * int(a > 0), q, [1.0] * int(b > 0)])

    def _corner(self, t: int, i: int) -> list[np.ndarray]:
        """Where the inner outline of a triangle passes its corner i: one place, or two (arriving, leaving)."""
        k, I = self.k, np.eye(3)  # noqa: E741
        v, o, a, j, h = k.V[t, i], k.te[t, i], k.te[t, (i + 2) % 3], (i + 1) % 3, (i + 2) % 3
        if not self.cv[v]:
            return [I[i]]

        def split(e, to):
            d = self.dl[e, int(k.E[e, 1] == v)] / k.len[e]
            return (1 - d) * I[i] + d * I[to]

        if self.F[o] and self.F[a]:
            u, w = k.p[k.V[t, j]] - k.p[v], k.p[k.V[t, h]] - k.p[v]
            lu, lw = np.linalg.norm(u), np.linalg.norm(w)
            sn = max(float(np.linalg.norm(np.cross(u / lu, w / lw))), 0.12)
            x, y = min(self.r[a] / sn / lu, 0.3), min(self.r[o] / sn / lw, 0.3)
            return [(1 - x - y) * I[i] + x * I[j] + y * I[h]]
        if self.F[o]:
            return [split(a, h)]
        if self.F[a]:
            return [split(o, j)]
        return [split(a, h), split(o, j)]

    @staticmethod
    def _spoke(p, n, q, m, s):
        """Points at shares s on the round line from p (direction n) to q (direction m), and their directions."""
        s = np.asarray(s, float)[:, None]
        e = q - p
        b1, b2 = p + (e - (e @ n) * n) / 3, q - (e - (e @ m) * m) / 3
        return (1 - s) ** 3 * p + 3 * s * (1 - s) ** 2 * b1 + 3 * s**2 * (1 - s) * b2 + s**3 * q, unit(n * (1 - s) + m * s)

    def _build(self) -> None:
        k, m, I = self.k, self.m, np.eye(3)  # noqa: E741
        rows, at, polys = {}, {}, []
        for t in range(k.nt):                            # the inner outline of each triangle
            c, poly = [self._corner(t, i) for i in range(3)], []
            for i in range(3):
                e, j = k.te[t, i], (i + 1) % 3
                poly += c[i]
                q = self.par[e] if k.ts[t, i] else 1 - self.par[e][::-1]
                if self.F[e]:
                    R = c[i][-1] * (1 - q)[:, None] + c[j][0] * q[:, None]
                    p, n = k.sample(t, R)
                    rows[t, i] = R, p, n
                    poly += list(R[1:-1])
                else:
                    q = q[(q > 1e-9) & (q < 1 - 1e-9)]
                    q = q[int(self.cv[k.V[t, i]]):len(q) - int(self.cv[k.V[t, j]])]
                    poly += [(1 - x) * I[i] + x * I[j] for x in q]
            polys.append(np.array(poly))
            for i in range(3):
                if self.cv[k.V[t, i]]:
                    at.setdefault(int(k.V[t, i]), []).append((t, i, np.array(c[i])))
        mid, hem = {}, {}                                # of each edge: its middle row; of each border: what is needed to turn it in
        for e in np.flatnonzero(self.F):
            q = self.par[e]
            X = k.x[k.de[e]]
            C = _lerp(q, np.linspace(0, 1, len(X)), X)
            A, N = [], []
            for t, i in k.L[e]:
                _, p, n = rows[t, i]
                way = slice(None) if k.ts[t, i] else slice(None, None, -1)
                A.append(p[way])
                N.append(n[way])
            if self.F[e] == 1:
                mid[e] = [0.25 * A[0] + 0.5 * C + 0.25 * A[1], unit(N[0] + N[1])]
            else:
                tg = unit(_lerp(q, np.linspace(0, 1, len(X)), unit(np.gradient(X, axis=0))))
                n = unit(N[0] - dot(N[0], tg)[:, None] * tg)
                t, i = k.L[e][0]
                d = unit(np.cross(n, tg)) * (1 if k.ts[t, i] else -1)                                 # into the sheet
                hem[e] = [C, d, n, self.r[e]]
        arc = lambda C, d, n, r, a: (C + d * r * (1 - math.sin(a)) - n * r * (1 - math.cos(a)), unit(n * math.cos(a) - d * math.sin(a)))  # noqa: E731
        vmid, vhem, inc = {}, {}, {}
        for e in np.flatnonzero(self.F):
            for j in (0, 1):
                inc.setdefault(int(k.E[e, j]), []).append((int(e), j))
        for v, l in at.items():                          # one place and direction for all that meet at a corner  # noqa: E741
            par = list(range(len(l)))

            def root(a, par=par):
                while par[a] != a:
                    a = par[a]
                return a

            for a, (t, i, _) in enumerate(l):            # triangles joined over a plain edge count as one side
                for b, (u, j, _) in enumerate(l[:a]):
                    if any(not self.F[e] for e in set(k.te[t, [i, (i + 2) % 3]].tolist()) & set(k.te[u, [j, (j + 2) % 3]].tolist())):
                        par[root(a)] = root(b)
            S: dict = {}
            for a, (t, i, c) in enumerate(l):
                p, n = k.sample(t, c)
                S.setdefault(root(a), []).append((p.mean(0), n.mean(0)))
            mp = np.mean([np.mean([a for a, _ in x], 0) for x in S.values()], 0)
            mn = unit(np.sum([unit(np.sum([b for _, b in x], 0)) for x in S.values()], 0))
            C, op = k.x[v], [(e, j) for e, j in inc[v] if self.F[e] == 2]
            if not op:
                vmid[v] = C + 0.5 * (mp - C), mn
                continue
            D = np.array([hem[e][1][0 if j == 0 else -1] for e, j in op])
            r = float(np.mean([self.r[e] for e, _ in op]))
            dm = unit(D.sum(0)) if np.linalg.norm(D.sum(0)) > 0.2 else unit(mp - C)
            hn = unit(mn - (mn @ dm) * dm)
            miter = 1 / max(float(np.mean(D @ dm)), 0.4)                                              # at a corner of the border the rounding reaches further in
            vhem[v] = C, dm * miter, hn, r, dm
            p, _ = arc(C, dm * miter, hn, r, math.pi / 4)
            vmid[v] = p, unit(hn - dm)
        half = np.arange(m + 1) / m
        for t in range(k.nt):
            self._inside(t, polys[t])
            for i in range(3):
                e, j, v = k.te[t, i], (i + 1) % 3, int(k.V[t, i])
                way = slice(None) if k.ts[t, i] else slice(None, None, -1)
                if self.F[e]:
                    R, p, n = rows[t, i]
                    u = np.linspace(0, 1, len(p))[:, None]
                    E3 = I[i] * (1 - u) + I[j] * u
                    ends = [vmid[v], vmid[int(k.V[t, j])]]
                    PP, NN = np.empty((m + 1, len(p), 3)), np.empty((m + 1, len(p), 3))
                    if self.F[e] == 1:
                        other = next((o for o in k.L[e] if o != (t, i)), None)
                        _, p2, n2 = rows[other]
                        p2, n2 = p2[::-1], n2[::-1]
                        X = k.x[k.de[e]]
                        C = _lerp(self.par[e], np.linspace(0, 1, len(X)), X)[way]
                        M = unit(n + n2)
                        for q, s in enumerate(half / 2):
                            PP[q] = (1 - s) ** 2 * p + 2 * s * (1 - s) * C + s * s * p2
                            NN[q] = unit(n * (1 - 2 * s) + M * 2 * s)
                    else:
                        C, d, hn, r = hem[e]
                        for q, s in enumerate(half):
                            PP[q], NN[q] = arc(C[way], d[way], hn[way], r, s * math.pi / 4)
                    PP[0], NN[0] = p, n
                    for w, (b, z) in zip((0, -1), ends):
                        PP[:, w], NN[:, w] = self._spoke(p[w], n[w], b, z, half)
                    BB = R[None] * (1 - half)[:, None, None] + E3[None] * half[:, None, None]
                    self._strip(t, PP, NN, BB)
                    if self.F[e] == 2:
                        ang = np.r_[np.linspace(math.pi / 4, math.pi / 2, m + 1)]
                        PP, NN = np.empty((m + 2, len(p), 3)), np.empty((m + 2, len(p), 3))
                        for q, a in enumerate(ang):
                            PP[q], NN[q] = arc(C[way], d[way], hn[way], r, a)
                            for w, x in zip((0, -1), (v, int(k.V[t, j]))):
                                PP[q, w], NN[q, w] = arc(*vhem[x][:4], a)
                                NN[q, w] = unit(vhem[x][2] * math.cos(a) - vhem[x][4] * math.sin(a))
                        PP[-1] = C[way] - hn[way] * self.hem
                        NN[-1] = -d[way]
                        for w, x in zip((0, -1), (v, int(k.V[t, j]))):
                            PP[-1, w], NN[-1, w] = vhem[x][0] - vhem[x][2] * self.hem, -vhem[x][4]
                        deep = np.r_[np.linspace(0, 0.6, m + 1), 1.0] * self.hem / max(float(k.alt[t]), 1e-6)
                        self._strip(t, PP, NN, E3[None] + (E3 - R)[None] * deep[:, None, None], wide=True)
                elif self.cv[v] and not self.F[k.te[t, (i + 2) % 3]]:                                  # between two plain edges: from the inner outline to the corner
                    c = np.array(self._corner(t, i))
                    p, n = k.sample(t, c)
                    b, z = vmid[v]
                    A, B = self._spoke(p[0], n[0], b, z, half), self._spoke(p[1], n[1], b, z, half)
                    BB = np.stack([c[0] * (1 - half)[:, None] + I[i] * half[:, None], c[1] * (1 - half)[:, None] + I[i] * half[:, None]], 1)
                    self._strip(t, np.stack([A[0], B[0]], 1), np.stack([A[1], B[1]], 1), BB)

    def _strip(self, t: int, P, N, B, wide: bool = False) -> None:
        """Rows (r, n, 3) from the inner outline outwards."""
        r, n = P.shape[:2]
        i = np.arange(r * n).reshape(r, n)
        a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
        self._put(t, P.reshape(-1, 3), N.reshape(-1, 3), B.reshape(-1, 3), np.concatenate([np.stack([a, c, b], 1), np.stack([a, d, c], 1)]), wide)

    def _inside(self, t: int, poly: np.ndarray) -> None:
        k = self.k
        ids, Bc, _, dq, T2 = k.sub[t]
        q = poly @ T2
        keep = [0]
        for a in range(1, len(q)):
            if np.linalg.norm(q[a] - q[keep[-1]]) > 1e-7:
                keep.append(a)
        if len(keep) > 1 and np.linalg.norm(q[keep[-1]] - q[0]) < 1e-7:
            keep = keep[:-1]
        B, q = poly[keep], q[keep]
        nb = len(q)
        if nb < 3 or abs(L.area2(q)) < 1e-12:
            return
        need = [(i, (i + 1) % nb) for i in range(nb)]

        def net(q):
            F = L.net_of(q, need)
            if len(F):
                m = q[F].mean(1)
                b = (F < nb).all(1)
                ok = np.ones(len(F), bool)
                ok[b] = L.inside(m[b], q[:nb])
                F = F[ok]
            return F

        P, N = k.sample(t, B)
        own = Bc.min(1) > 1e-6
        own[own] = L.inside(dq[own], q)
        cx, cb, cn, cq = k.x[ids[own]], Bc[own], k.nor[t][own], dq[own]
        far = np.array([np.linalg.norm(c - q, axis=1).min() for c in cq]) > 0.003 if len(cq) else np.zeros(0, bool)
        cx, cb, cn, cq = cx[far], cb[far], cn[far], cq[far]
        F = net(q)
        for _ in range(60):                              # places that are far from the true sheet become corners, the furthest in each triangle first, until none is far
            if not len(F) or not len(cq):
                break
            f, w = _within(cq, q, F)
            er = np.linalg.norm((P[F[f]] * w[..., None]).sum(1) - cx, axis=1) / self.tol
            ea = np.arccos(np.clip(dot(unit((N[F[f]] * w[..., None]).sum(1)), cn), -1, 1)) / (self.turn * SHADE)
            s = np.maximum(er, ea)
            o = np.lexsort((-s, f))
            o = o[np.r_[True, f[o][1:] != f[o][:-1]]]
            o = o[s[o] >= max(1.0, 0.2 * float(s.max()))]
            if not len(o):
                break
            o = o[np.argsort(-s[o], kind="stable")]
            room = 0.45 * np.sqrt(np.abs(cross2(q[F[f[o], 1]] - q[F[f[o], 0]], q[F[f[o], 2]] - q[F[f[o], 0]])))
            take = [0]
            for i in range(1, len(o)):                   # neighbours do not go at the same time
                if np.linalg.norm(cq[o[take]] - cq[o[i]], axis=1).min() > max(room[i], 0.003):
                    take.append(i)
            b = o[take]
            q, P, N, B = np.concatenate([q, cq[b]]), np.concatenate([P, cx[b]]), np.concatenate([N, cn[b]]), np.concatenate([B, cb[b]])
            stay = np.linalg.norm(cq[:, None] - cq[b][None], axis=2).min(1) > 0.003
            cx, cb, cn, cq = cx[stay], cb[stay], cn[stay], cq[stay]
            F = net(q)
        if not len(F):
            self.missing.append(P.mean(0))
            return
        self._put(t, P, N, B, F)

    def _put(self, t: int, P, N, B, F, wide: bool = False) -> None:
        k = self.k
        uv = np.full((len(P), 2), np.nan) if k.uv[t] is None else B @ k.uv[t]
        self.out.setdefault(k.stuff[t], []).append((P[F], N[F], uv[F]))

    def part(self) -> tuple[list[Net], int]:
        nets, bad = [], 0
        for stuff, l in self.out.items():  # noqa: E741
            P, N, U = (np.concatenate([x[i] for x in l]).reshape(-1, c) for i, c in ((0, 3), (1, 3), (2, 2)))
            uv = not np.isnan(U).any()
            key = np.concatenate([np.round(P * 2e5), np.round(unit(N) * 800), *([np.round(U * 1e6)] if uv else [])], 1).astype(np.int64)
            _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
            T = inv.reshape(-1, 3)
            T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
            P = P[first]
            T = T[np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1) > 1e-11]
            nets.append(Net(P / self.k.k + self.k.lo, unit(N[first]), T, U[first] if uv else None, stuff))
        return nets, bad


def _lerp(q, u, X) -> np.ndarray:
    return np.stack([np.interp(q, u, X[:, i]) for i in range(X.shape[1])], 1)


class Sheet(Part):
    """A part that still knows its sketch: ``line`` finds lines of the cage on the finished surface."""

    def __init__(self, nets=(), lines: _Lines | None = None):
        super().__init__(nets)
        self._lines = lines

    def extra(self) -> dict:
        return self._lines.arrays()

    def line(self, *points, closed: bool = False) -> np.ndarray:
        """The line on the finished surface that follows the cage's edges through these cage points: the outline of a door that was drawn into the sketch, for seam(), press() and cut()."""
        k = self._lines
        X = (np.asarray(points, float) - k.lo) * k.k
        d = np.linalg.norm(k.p[None] - X[:, None], axis=2)
        i = d.argmin(1)
        if d.min(1).max() > 0.02:
            raise ShapeError(f"line: {np.round(points[int(d.min(1).argmax())], 4)} is no point of the cage")
        i = [*i, i[0]] if closed else list(i)
        out = []
        for a, b in zip(i, i[1:]):
            at = int(a)
            for e in k.path(int(a), int(b)):
                q = k.de[e] if k.E[e, 0] == at else k.de[e][::-1]
                at = int(q[-1])
                out.append(k.x[q[:-1]])
        out.append(k.x[[at]])
        return np.concatenate(out) / k.k + k.lo


@kept
def sheet(cage: Cage, sharp: float = 50.0, round: float | None = None, hem: float | None = None, corner: float = 40.0, loose: float | None = None,  # noqa: A002
          tol: float | None = None, turn: float = 15.0, fine: float = 1.0) -> Sheet:
    """The smooth skin over a cage. sharp: faces that meet at more than this angle (degrees) make a crisp edge; edges marked in the cage always do. round: radius of the
    crisp edges (None: a 1500th of the thing's size). hem: how deep open borders turn in (None: 4 times round; 0: they stay a bare border, for parts that are cut and
    thickened later). corner: lines that turn by more than this at a cage point have a corner there, below they run through it as a curve. loose: how far the sheet
    may pass a cage point to stay calm, metres (None: a 4000th of its size; 0: exactly through each). tol: how far the triangles may be off the true sheet, metres. turn: how
    much it may bend from one to the next, degrees; 8 gives calmer reflections on polished show pieces, for more triangles. fine: 2 = solved on a net twice as fine, for cages with small detail."""
    A = np.concatenate(cage.P) if cage.P else np.zeros((1, 3))
    size = float(np.linalg.norm(np.ptp(A, axis=0)))
    r = size / 1500 if round is None else round
    k = CAR / max(size, 1e-9)
    s = _Skin(cage, sharp, corner, (size / 4000 if loose is None else loose) * k, fine, r * k)
    f = _Final(s, min(tol or max(L.tolerance() * 0.8, size / 5000), size / 100) * k, turn, (4 * r if hem is None else hem) * k)
    if f.missing:
        x = f.missing[0] / k
        raise ShapeError(f"sheet: {len(f.missing)} faces of the sketch could not be filled, the first near ({x[0]:.3f}, {x[1]:.3f}, {x[2]:.3f}); look for points that lie on each other or a face that crosses itself")
    return Sheet(f.part()[0], _Lines(s.p, s.E, s.inner, s.x, s.de, s.k, s.lo))


sheet.remade = lambda parts, extra: Sheet(parts[0].nets, _Lines.of(extra))


__all__ = ["Cage", "Sheet", "sheet"]
