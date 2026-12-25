"""numpy reference for rocks (patina/tex/wgsl/pattern/rocks.wgsl): broken stones of every size, lying as they fell.

1. ``place`` (host, shared with the node): sizes from ``size`` down to ``smallest`` in steps of 0.8, one layer each. A layer
   has one candidate per cell of its own lattice; it stays if it still fits between the stones that lie there already
   (ellipses; a smaller stone may tuck under a larger one, gravel runs up to its low edges), and shrinks a little to fit. So
   every stone keeps its own outline and the gaps fill up, as in scree or crushed stone. Where ``patchy`` heaps them up, stones of
   like size may overlap: the smaller one rests on the larger and leans away from it (``rests``). Independent of the render size.
2. Each stone starts as a solid with seven sides, slanting or steep, and five faces on top, which leans its own way: one calm face,
   and steeper ones that cut it off nearer to the middle or farther out, so that they meet in ridges. Nothing on it is ruled: space is bent at the size of the stone (BEND) and frayed below it (FRAY, with ``rough``), each face bulges
   or is hollow (CURVE), and its edges are sharp in one place, broken away in the next (BREAK, CHIP). The highest surface wins,
   so stones hide what lies behind them. ``rounding`` melts the faces together and slants the sides (river pebbles).
   Proportions were set on the slopes of a scanned scree (tile 2 m, at 2 mm: 25/50/75/90/95 % = 11 22 39 56 64 degrees; here
   13 22 35 48 57): calm faces, few and steep edges, large stones nearly as tall for their size as small ones.
3. Its surface: noise of its own from the size of the stone down to the texel, with shallow layered breaks, and the small crests of
   split stone (HACKLE), strong on some stones and weak on others.

Heights are in units of ``size`` (the radius of the largest stones): the node returns 0.25 + h, so relief = size gives true
proportions. r = radius of one stone, z = height in r.
"""

from __future__ import annotations

import functools

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise, smooth

F32 = np.float32
U32 = np.uint32
STEP, CELL, REACH = 0.8, 1.75, 1.75       # size from layer to layer; lattice cell and largest extent of a stone, in radii
SIDES, TOPS, MORE = 7, 5, 2
TALL = -0.38                              # small stones are taller for their size: height goes with (r / size) ** TALL
BEND, FRAY, BREAK, CURVE, CHIP, HACKLE = F32(0.30), F32(0.05), F32(0.025), F32(0.20), F32(0.10), F32(0.75)     # how far from a cut solid, see 2.


def _u(h, c):
    return rng.u01(rng.hash2(h, U32(c), U32(0)))


def _ellipse(c, s, el, dx, dy):
    """Radius of a unit ellipse (axes sqrt(el), 1 / sqrt(el), turned by c, s) in the direction (dx, dy)."""
    d = np.hypot(dx, dy) + 1e-9
    a, b = (dx * c + dy * s) / d, (-dx * s + dy * c) / d
    return 1.0 / np.sqrt(a * a / el + b * b * el + 1e-9)


@functools.lru_cache(maxsize=16)
def place(seed: int, size: float, smallest: float, large: float, amount: float, patchy: float):
    """[(n, rk, (n, n, 4))] from the largest layer to the smallest: radius (0 = no stone in that cell), how high it rests on others
    (tile widths, before ``chunky``), and the direction in which it leans for that. Lengths in tile widths."""
    s, layers = U32(seed), []
    smallest = min(smallest, size)
    span = max(np.log(size / smallest), 1e-6)
    last = int(np.floor(np.log(max(size / smallest, 1)) / -np.log(STEP) + 1e-3))
    sizes = [size * STEP ** i for i in [*range(last + 1), *[max(last - 1, 0), last] * MORE]]      # gravel gets more tries: it fills the gaps
    for k, rk in enumerate(sizes):
        n = max(3 * int(1 / (3 * CELL * rk)), 3)                             # a stone never reaches past the next cell
        ks = rng.hash_seed(s, U32(10 + k))
        iy, ix = np.mgrid[0:n, 0:n]
        h = rng.hash2(ks, ix.astype(U32), iy.astype(U32))
        x, y = (ix + _u(h, 0)) / n, (iy + _u(h, 1)) / n
        ang, el = 2 * np.pi * _u(h, 4).astype(np.float64), 1 + 1.3 * _u(h, 5).astype(np.float64) ** 2
        small = np.log(size / rk) / span                                    # 0 = the largest, 1 = the smallest
        thin = noise(rng.hash_seed(s, U32(901)), x, y, 4, F32(4096), 4, 0.55)
        bare = smooth(-0.04, 0.12, thin) * patchy * np.clip(2.4 - 3 * small, 0, 1)
        want = _u(h, 2) < amount * np.clip(large + (1 - large) * 1.35 * small ** 1.2, 0, 1) * (1 - bare)
        L = dict(n=n, rk=rk, x=x, y=y, c=np.cos(ang), s=np.sin(ang), el=el, r=np.zeros((n, n)),
                 heap=smooth(-0.02, 0.14, -thin) * patchy, up=np.zeros((n, n)), lx=np.zeros((n, n)), ly=np.zeros((n, n)))
        jy, jx = np.nonzero(want)
        fit = (rk * (STEP + (1 - STEP) * _u(h, 3).astype(np.float64)))[jy, jx]
        low = 0.55 * rk

        def against(M, jy, jx, fit):
            ratio = rk / M["rk"]
            tuck = 0.7 * (1 - 0.75 * ratio)
            tuck = tuck + max(0.55 - tuck, 0) * L["heap"][jy, jx]                # in a heap they lie on each other
            solid = 0.45 + 0.55 * float(smooth(0.12, 0.5, F32(ratio)))      # gravel lies against the low edges of large stones
            m, X, Y = M["n"], x[jy, jx], y[jy, jx]
            c, sn, e = L["c"][jy, jx], L["s"][jy, jx], el[jy, jx]
            cy, cx = np.floor(Y * m).astype(np.int64), np.floor(X * m).astype(np.int64)
            for gy in range(-2, 3):
                for gx in range(-2, 3):
                    if abs(gx) + abs(gy) == 4:
                        continue
                    qy, qx = (cy + gy) % m, (cx + gx) % m
                    p = np.nonzero(M["r"][qy, qx] > 0)[0]
                    if not len(p):
                        continue
                    qy, qx = qy[p], qx[p]
                    dx, dy = M["x"][qy, qx] - X[p], M["y"][qy, qx] - Y[p]
                    dx, dy = dx - np.round(dx), dy - np.round(dy)
                    d = np.hypot(dx, dy) - solid * M["r"][qy, qx] * _ellipse(M["c"][qy, qx], M["s"][qy, qx], M["el"][qy, qx], dx, dy)
                    np.minimum.at(fit, p, d / (1 - tuck[p]) / _ellipse(c[p], sn[p], e[p], dx, dy))
            return fit

        for M in layers:
            fit = against(M, jy, jx, fit)
            ok = fit > low
            jy, jx, fit = jy[ok], jx[ok], fit[ok]
        for col in range(9):                                                # neighbours in the same layer: one after the other
            q = (jy % 3 == col // 3) & (jx % 3 == col % 3)
            if q.any():
                f = against(L, jy[q], jx[q], fit[q])
                ok = f > low
                L["r"][jy[q][ok], jx[q][ok]] = f[ok]
        layers.append(L)
        for M in [M for M in layers if rk > 0.25 * M["rk"]]:
            _rests(L, M, size)
    return [(L["n"], L["rk"], np.stack([L["r"], L["up"], L["lx"], L["ly"]], -1).astype(F32)) for L in layers]


def _rests(L, M, size):
    """Lift the stones of layer L that overlap a larger one of layer M onto it, and lean them away from it."""
    jy, jx = np.nonzero(L["r"] > 0)
    X, Y, r, m = L["x"][jy, jx], L["y"][jy, jx], L["r"][jy, jx], M["n"]
    c, sn, e = L["c"][jy, jx], L["s"][jy, jx], L["el"][jy, jx]
    cy, cx = np.floor(Y * m).astype(np.int64), np.floor(X * m).astype(np.int64)
    up, lx, ly = L["up"][jy, jx], L["lx"][jy, jx], L["ly"][jy, jx]
    below = M["up"].copy()
    for gy in range(-2, 3):
        for gx in range(-2, 3):
            qy, qx = (cy + gy) % m, (cx + gx) % m
            R = M["r"][qy, qx]
            p = np.nonzero(R > r)[0]
            if not len(p):
                continue
            qy, qx, R = qy[p], qx[p], R[p]
            dx, dy = X[p] - M["x"][qy, qx], Y[p] - M["y"][qy, qx]
            dx, dy = dx - np.round(dx), dy - np.round(dy)
            d = np.hypot(dx, dy) + 1e-9
            over = (R * _ellipse(M["c"][qy, qx], M["s"][qy, qx], M["el"][qy, qx], dx, dy) + r[p] * _ellipse(c[p], sn[p], e[p], dx, dy) - d) / r[p]
            on = np.clip((over - 0.22) / 0.35, 0, 1) * np.clip((r[p] / R - 0.25) / 0.2, 0, 1)
            h = on * (below[qy, qx] + 0.36 * R * (R / size) ** TALL)
            q = h > up[p]
            up[p[q]], lx[p[q]], ly[p[q]] = h[q], (on * dx / d)[q], (on * dy / d)[q]
    L["up"][jy, jx], L["lx"][jy, jx], L["ly"][jy, jx] = up, lx, ly


def layers_of(ctx, p):
    w = float(ctx.size[0])
    return place(int(rng.hash_seed(ctx.seed, p["seed"])), round(float(p["size"]) / w, 7), round(float(p["smallest"]) / w, 7),
                 round(float(p["large"]), 6), round(float(p["amount"]), 6), round(float(p["patchy"]), 6))


def build_table(layers):
    """float32 (rows, 4): one row (cells per side, first cell, layer radius, first id - 1) per layer, then a row per cell, as ``place`` gives them."""
    head, start = [], 0
    for n, rk, _ in layers:
        head.append((n, start, rk, start))
        start += n * n
    return np.concatenate([np.asarray(head, F32), *[c.reshape(-1, 4) for _, _, c in layers]]).astype(F32)


def _smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), F32(0)) / k
    return (np.minimum(a, b) - h * h * k * F32(0.25)).astype(F32)


def rocks(ctx, inputs, p):
    w, h = ctx.size
    W, one, half, tau = F32(w), F32(1), F32(0.5), F32(2 * np.pi)
    U, V = np.meshgrid(((np.arange(w, dtype=F32) + half) / W).astype(F32), ((np.arange(h, dtype=F32) + half) / F32(h)).astype(F32))
    U, V = U.ravel(), V.ravel()
    s = rng.hash_seed(ctx.seed, p["seed"])
    size, smallest = F32(p["size"]) / W, F32(min(p["smallest"], p["size"])) / W
    chunky, rough, blunt = F32(0.15) + F32(0.60) * F32(p["chunky"]), F32(0.30) * F32(p["rough"]), F32(0.03) + F32(0.6) * F32(p["rounding"])
    worn = smooth(0, 0.8, F32(p["rounding"]))                             # slanting all round, and no lower for it
    density = inputs.get("density")

    def ground(u, v):
        return (size * F32(0.07) * noise(rng.hash_seed(s, U32(900)), u, v, 3, W, 6, 0.5)).astype(F32)

    grit = int(np.floor(half / smallest + half))
    H = (ground(U, V) + smallest * F32(0.5) + smallest * F32(1.1) * noise(rng.hash_seed(s, U32(902)), U, V, grit, W, 6, 0.65)).astype(F32)
    ID, FACE, R, UV = np.zeros(w * h, U32), np.zeros(w * h, U32), np.zeros(w * h, F32), np.full((w * h, 2), half, F32)
    first = 0
    for k, (n, rk, stones) in enumerate(layers_of(ctx, p)):
        ks, rk = rng.hash_seed(s, U32(10 + k)), F32(rk)
        bx, by = (noise(rng.hash_seed(ks, U32(c)), U, V, n * 2, W, 2, 0.5) for c in (80, 81))
        fx, fy = (noise(rng.hash_seed(ks, U32(c)), U, V, n * 6, W, 5, 0.6) for c in (82, 83))
        X = (U + rk * (BEND * bx + FRAY * F32(p["rough"]) * fx)).astype(F32)
        Y = (V + rk * (BEND * by + FRAY * F32(p["rough"]) * fy)).astype(F32)
        soft = (blunt + BREAK * smooth(-0.08, 0.22, noise(rng.hash_seed(ks, U32(84)), U, V, n * 3, W, 3, 0.5))).astype(F32)
        IX, IY = np.floor(X * F32(n)).astype(np.int64), np.floor(Y * F32(n)).astype(np.int64)
        for gy in (-1, 0, 1):
            for gx in (-1, 0, 1):
                cx, cy = (IX + gx) % n, (IY + gy) % n
                r, up, lx, ly = stones[cy, cx].T
                q = np.nonzero(r > 0)[0]
                hs = rng.hash2(ks, cx[q].astype(U32), cy[q].astype(U32))
                r, sx, sy = r[q], ((cx[q].astype(F32) + _u(hs, 0)) / F32(n)).astype(F32), ((cy[q].astype(F32) + _u(hs, 1)) / F32(n)).astype(F32)
                dx, dy = X[q] - sx, Y[q] - sy
                dx, dy = ((dx - np.floor(dx + half)) / r).astype(F32), ((dy - np.floor(dy + half)) / r).astype(F32)
                near = dx * dx + dy * dy < F32(REACH * REACH)
                if density is not None:
                    at = np.asarray(density, F32)[np.minimum((sy * F32(h)).astype(np.int64), h - 1), np.minimum((sx * W).astype(np.int64), w - 1)]
                    near &= _u(hs, 9) < at
                q, hs, r, sx, sy, dx, dy, cx, cy, up, lx, ly = (v[near] for v in (q, hs, r, sx, sy, dx, dy, cx[q], cy[q], up[q], lx[q], ly[q]))
                if not len(q):
                    continue
                a, el = tau * _u(hs, 4), np.sqrt(one + F32(1.3) * _u(hs, 5) * _u(hs, 5)).astype(F32)
                c, d = np.cos(a), np.sin(a)
                qx, qy = ((dx * c + dy * d) / el).astype(F32), ((dy * c - dx * d) * el).astype(F32)
                sides, melt = None, soft[q]
                face, low = np.zeros(len(q), U32), np.full(len(q), F32(1e9))
                for j in range(SIDES):                                  # broken off steeply, a few of them slanting
                    th, o = tau / F32(SIDES) * (F32(j) + F32(0.85) * (_u(hs, 20 + j) - half)), _u(hs, 40 + j)
                    steep = np.where(o < F32(0.15), F32(0.7) + F32(4.0) * o, F32(4.0) + F32(10.0) * o)
                    steep = (steep * (one - worn) + (F32(1.4) + F32(0.8) * o) * worn).astype(F32)
                    t = qy * np.cos(th) - qx * np.sin(th)
                    curve = (CURVE * _u(hs, 90 + j) - F32(0.3) * CURVE) * t * t
                    z = (steep * (F32(0.92) + F32(0.16) * worn + F32(0.26) * _u(hs, 30 + j) - qx * np.cos(th) - qy * np.sin(th) - curve) - F32(0.04)).astype(F32)
                    sides = z if sides is None else _smin(sides, z, melt)
                    face, low = np.where(z < low, U32(j), face), np.minimum(z, low)
                rel = r / size
                tilt, ta = (F32(0.45) - F32(0.12) * rel) * _u(hs, 80), tau * _u(hs, 81)
                gx_, gy_ = tilt * np.cos(ta) + F32(0.5) * (lx * c + ly * d), tilt * np.sin(ta) + F32(0.5) * (ly * c - lx * d)
                lift = F32(0.20) * (F32(0.55) + F32(0.9) * _u(hs, 6)) + F32(0.78) * np.sqrt(gx_ * gx_ + gy_ * gy_) + F32(0.45) * worn
                lean, top, turn = qx * gx_ + qy * gy_, None, _u(hs, 82)
                tall = (chunky * F32(1.45) * rel ** F32(TALL)).astype(F32)
                for j in range(TOPS):                                   # a calm face, and steeper ones that cut it off
                    th = tau * (turn + (F32(j) + F32(0.8) * (_u(hs, 50 + j) - half)) / F32(TOPS))
                    m = F32(0.04) + F32(0.14) * _u(hs, 60) if j == 0 else F32(0.22) + F32(0.80) * _u(hs, 60 + j) * _u(hs, 60 + j)
                    at_ = F32(0) if j == 0 else F32(0.04) + F32(0.56) * _u(hs, 110 + j)
                    z = (lift + m * at_ - lean - m * (qx * np.cos(th) + qy * np.sin(th))
                         - (F32(1.4) * CURVE * _u(hs, 100 + j) - F32(0.45) * CURVE) * (qx * qx + qy * qy)).astype(F32)
                    top = z if top is None else _smin(top, z, melt)
                    face, low = np.where(z * tall < low, U32(SIDES + j), face), np.minimum(z * tall, low)
                top = (top * tall).astype(F32)
                z, arris = _smin(sides, top, melt), np.maximum(one - np.abs(sides - top) / F32(0.4), F32(0))
                ident = (U32(first + 1) + cy.astype(U32) * U32(n) + cx.astype(U32)).astype(U32)
                key = rng.hash_seed(rng.hash_seed(s, U32(5)), ident)
                n1, n2 = noise(key, U[q], V[q], n, W, 10, 0.55), noise(rng.hash_seed(key, U32(1)), U[q], V[q], n * 2, W, 7, 0.55)
                n3 = noise(rng.hash_seed(key, U32(2)), U[q], V[q], n * 4, W, 8, 0.62)
                z = (z + rough * (n1 - F32(0.17) * smooth(0, 0.10, n2 - F32(0.05)) - F32(0.17) * smooth(0, 0.08, n1 - F32(0.08))
                                  - CHIP * arris * smooth(-0.02, 0.10, n2) + HACKLE * (F32(0.25) + F32(0.75) * _u(hs, 83)) * (F32(0.10) - np.abs(n3)))).astype(F32)
                z = (ground(sx, sy) + chunky * F32(1.45) * up + r * z).astype(F32)
                t = z > H[q]
                q = q[t]
                H[q], ID[q], R[q], FACE[q] = z[t], ident[t], r[t], (ident[t] * U32(16) + face[t]).astype(U32)
                UV[q] = np.stack([half + F32(0.3) * qx[t], half + F32(0.3) * qy[t]], -1)
        first += n * n
    shape = (h, w)
    span = np.maximum(np.log(size / smallest), F32(1e-3))
    rel = np.where(ID > 0, np.clip(one - np.log(size / np.maximum(R, F32(1e-9))) / span, 0, 1), F32(0))
    return {"height": np.clip(F32(0.25) + H / size, 0, 1).astype(F32).reshape(shape), "id": ID.reshape(shape), "face": FACE.reshape(shape),
            "ground": (ID == 0).astype(F32).reshape(shape), "large": rel.astype(F32).reshape(shape),
            "uv": np.clip(UV, 0, 1).astype(F32).reshape(h, w, 2)}
