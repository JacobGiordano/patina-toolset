"""numpy reference for aggregate (patina/tex/wgsl/pattern/aggregate_*.wgsl): broken stone held in a binder.

One pass per size of stone, the largest first, three tries each (``sizes``, host, shared with the node). In every pass
- a loose grid has at most one stone per cell; it asks how much room there is at its middle between the stones that lie there already, shrinks to
  fit, and stays away where it would have to become much smaller than its size: so the sand fills what the gravel leaves, and no two overlap;
- a stone is cut by five to seven straight breaks, longer than wide, in a space that is bent at its own size and below: broken, never ruled. Each
  side slants as much as it likes, and its top is one calm face that leans its own way with one or two steeper ones (``angular`` 0: a dome);
- ``gone`` is read once per stone, at its middle, against the stone's own hold: a stone falls out whole or stays whole.

The last pass lays the binder between them (sand and lumps), sinks the low side of a stone in it, digs a socket for every lost stone and opens the
binder where ``gone`` comes near 1, down to an uneven floor with loose grit in it.

Heights inside are texels over the binder; the node returns 0.6 + height / (2 size), so relief = 2 size gives true proportions.
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise, smooth

F32, U32, TAU = np.float32, np.uint32, np.float32(6.2831853)
STEP, CELL, TRIES = 0.72, 1.8, 3
FAR = F32(1e4)


def sizes(size: float, smallest: float, amount: float, large: float, w: int) -> list[dict]:
    """One pass per entry, the largest stones first (tile widths in, texels out)."""
    smallest = min(smallest, size)
    last = max(int(math.floor(math.log(size / smallest) / -math.log(STEP) + 0.5)), 0)
    out, first = [], 1
    for k in range(last + 1):
        radius = 0.5 * size * (smallest / size) ** (k / max(last, 1))
        share = amount * (large + (1 - large) * (k / last if last else 1.0))
        cells = min(max(int(round(1 / (CELL * radius))), 3), 2048)
        for t in range(TRIES):
            if radius * w >= 0.35:
                out.append(dict(radius=radius * w, share=share, cells=cells, first=first, level=k * TRIES + t))
            first += cells * cells
    return out


def grid(size):
    w, h = size
    return np.meshgrid(((np.arange(w, dtype=F32) + F32(0.5)) / F32(w)).astype(F32), ((np.arange(h, dtype=F32) + F32(0.5)) / F32(h)).astype(F32))


def per_tile(x, lo, hi) -> int:
    return int(min(max(int(F32(x)), lo), hi))


def _draw(h, a):
    return rng.u01(rng.hash2(h, U32(a), U32(0)))


def _at(img, x, y):
    """The texel at whole coordinates, wrapped."""
    return img[np.mod(y.astype(np.int64), img.shape[0]), np.mod(x.astype(np.int64), img.shape[1])]


def _bilinear(img, x, y):
    fx, fy = np.floor(x), np.floor(y)
    wx, wy = (x - fx).astype(F32), (y - fy).astype(F32)
    a, b, d, e = _at(img, fx, fy), _at(img, fx + 1, fy), _at(img, fx, fy + 1), _at(img, fx + 1, fy + 1)
    one = F32(1)
    return ((a * (one - wx) + b * wx) * (one - wy) + (d * (one - wx) + e * wx) * wy).astype(F32)


def _shape(h, qx, qy, r, angular):
    """Texels to the outline of stone h at q from its middle, and how high its slanted sides reach there."""
    turn, long = TAU * _draw(h, 4), F32(1) + F32(0.42) * _draw(h, 5)
    cs, sn = np.cos(turn), np.sin(turn)
    x, y = (cs * qx + sn * qy) / long, (cs * qy - sn * qx) * long
    far = np.sqrt(x * x + y * y)
    ball = far - F32(0.86) * r
    k = U32(5) + rng.hash2(h, U32(6), U32(0)) % U32(3)
    d, side = np.full(r.shape, -FAR), np.full(r.shape, FAR)
    for m in range(7):
        a = TAU * (F32(m) + F32(0.75) * _draw(h, 10 + m)) / k.astype(F32)
        e = np.cos(a) * x + np.sin(a) * y - r * (F32(0.66) + F32(0.34) * _draw(h, 20 + m))
        d = np.where(m < k, np.maximum(d, e), d)
        side = np.where(m < k, np.minimum(side, -e * F32(0.6) * np.exp(F32(3.4) * _draw(h, 30 + m))), side)
    dome = F32(1.15) * r * (F32(1) - np.clip(far / (F32(0.86) * r), 0, 1))
    out = far > F32(1.5) * r
    return np.where(out, ball, ball + (d - ball) * angular).astype(F32), np.where(out, F32(-1), dome + (side - dome) * angular).astype(F32)


def _lay(state, ident, L, p, gone, expose, s0, U, V, size):
    w, hgt = size
    W, n, radius = F32(w), L["cells"], F32(L["radius"])
    proud, angular, rough = F32(p["proud"]), F32(p["angular"]), F32(p["rough"])
    key = rng.hash_seed(s0, U32(100 + L["level"]))
    f = min(max(n // 2, 2), 1024)
    much = radius * (F32(0.25) + F32(0.6) * rough)
    X = (U * W + much * noise(rng.hash_seed(key, 1), U, V, f, W, 5, 0.55)).astype(F32)
    Y = (V * F32(hgt) + much * noise(rng.hash_seed(key, 2), U, V, f, W, 5, 0.55)).astype(F32)
    cw, ch = F32(W / F32(n)), F32(F32(hgt) / F32(n))
    cx, cy = np.floor(X / cw).astype(np.int64), np.floor(Y / ch).astype(np.int64)
    best, nxt = np.full(X.shape, FAR), np.full(X.shape, FAR)
    mx, my, mr, mside = (np.zeros(X.shape, F32) for _ in range(4))
    mh, mcell = np.zeros(X.shape, U32), np.zeros(X.shape, np.int64)
    for gy in (-1, 0, 1):
        for gx in (-1, 0, 1):
            qx, qy = np.mod(cx + gx, n), np.mod(cy + gy, n)
            h = rng.hash2(key, qx.astype(U32), qy.astype(U32))
            x = (((cx + gx).astype(F32) + F32(0.08)) + F32(0.84) * _draw(h, 1)) * cw
            y = (((cy + gy).astype(F32) + F32(0.08)) + F32(0.84) * _draw(h, 2)) * ch
            room = _bilinear(state[0], x - F32(0.5), y - F32(0.5))
            r = np.minimum(radius * (F32(0.72) + F32(0.28) * _draw(h, 3)), F32(1.05) * room).astype(F32)
            there = (_draw(h, 0) < F32(L["share"])) & (r >= F32(0.55) * radius)
            d, side = _shape(h, X - x, Y - y, np.where(there, r, F32(1)), angular)
            d = np.where(there, d, np.inf).astype(F32)
            on = d < best
            nxt = np.where(on, best, np.minimum(nxt, d))
            best = np.where(on, d, best)
            mx, my, mr, mside = (np.where(on, a, b) for a, b in ((x, mx), (y, my), (r, mr), (side, mside)))
            mh, mcell = np.where(on, h, mh), np.where(on, qy * n + qx, mcell)
    new = best < state[0]
    h, r = mh, np.where(new, mr, F32(1))
    tx, ty = np.floor(mx), np.floor(my)
    stand = proud if expose is None else proud * np.clip(_at(expose, tx, ty), 0, 1)
    x, y = (X - mx) / r, (Y - my) / r
    a = TAU * _draw(h, 40)
    lie = stand * (F32(0.10) + F32(0.75) * _draw(h, 41))
    z = lie + F32(0.55) * stand * _draw(h, 42) * (np.cos(a) * x + np.sin(a) * y)
    for m in range(2):
        b = TAU * _draw(h, 43 + m)
        steep = F32(0.5) + F32(1.3) * _draw(h, 45 + m)
        z = np.minimum(z, lie + stand * steep * (F32(0.05) + F32(0.7) * _draw(h, 47 + m) - np.cos(b) * x - np.sin(b) * y))
    z = lie + (z - lie) * angular
    z = np.minimum(z * r, mside)
    z = z + F32(0.22) * rough * r * noise(rng.hash_seed(h, 3), U, V, per_tile(W / radius, 2, 1024), W, 5, 0.7)
    if gone is not None:
        r = np.where(_at(gone, tx, ty) > F32(0.03) + F32(0.85) * _draw(h, 50), -r, r)
    out = [np.where(new, a, b).astype(F32) for a, b in ((best, state[0]), (np.minimum(state[0], nxt), np.minimum(state[1], best)), (z, state[2]), (r, state[3]))]
    return out, np.where(new, L["first"] + mcell, ident).astype(U32)


def aggregate(ctx, inputs, p):
    w, hgt = ctx.size
    W, (U, V) = F32(w), grid(ctx.size)
    size, small, rough, depth, one = F32(p["size"]), F32(p["smallest"]), F32(p["rough"]), F32(p["depth"]), F32(1)
    gone, expose = (None if inputs.get(n) is None else np.asarray(inputs[n], F32) for n in ("gone", "expose"))
    s0 = rng.hash_seed(ctx.seed, p["seed"])
    state, ident = [np.full((hgt, w), v, F32) for v in (FAR, FAR, 0, 0)], np.zeros((hgt, w), U32)
    for level in sizes(p["size"] / w, p["smallest"] / w, p["amount"], p["large"], w):
        state, ident = _lay(state, ident, level, p, gone, expose, s0, U, V, ctx.size)
    near, nxt, z, r = state
    stand = F32(p["proud"]) if expose is None else F32(p["proud"]) * np.clip(expose, 0, 1)
    g = F32(0) if gone is None else np.clip(gone, 0, 1)
    kept, lost, r = r > 0, r < 0, np.abs(r)
    d = np.maximum(near, F32(0.06) * r + F32(0.15) - F32(0.5) * (nxt - near))
    cover = np.clip(F32(0.5) - d, 0, 1)
    grain = noise(rng.hash_seed(s0, 5), U, V, per_tile(F32(1.2) * W / small, 2, 1024), W, 4, 0.8)
    lump = noise(rng.hash_seed(s0, 6), U, V, per_tile(F32(0.35) * W / size, 2, 1024), W, 4, 0.6)
    b = min(small, F32(0.5) * size) * (F32(0.15) + F32(0.85) * rough) * (F32(0.9) * grain + F32(0.5) * lump * stand)
    rise = (z - lump * F32(0.35) * stand * r) / (F32(0.10) * r + F32(0.25))
    stone = np.where(kept, cover * np.clip(one + rise, 0, 1), F32(0)).astype(F32)
    bowl = np.where(lost, smooth(0.35, F32(-0.75) * r, d + F32(0.5) * r * grain), F32(0))
    h = np.where(kept, b + (z - b) * stone, b - bowl * depth * r * (F32(1.1) + F32(0.5) * lump))
    silt = noise(rng.hash_seed(s0, 7), U, V, per_tile(F32(0.12) * W / size, 2, 1024), W, 6, 0.72)
    part = smooth(F32(0.30) + F32(0.45) * stone, F32(0.65) + F32(0.30) * stone, g + F32(0.4) * silt * (one - stone))
    floor = -depth * size * np.clip(F32(0.85) - F32(1.7) * silt, F32(0.3), F32(1.2))
    h = h + (floor - h) * part
    hole = np.maximum(bowl * F32(0.65), part * np.clip(F32(0.9) - F32(1.3) * silt, F32(0.45), one))
    stone = stone * (one - part)
    return {"height": np.clip(F32(0.6) + F32(0.5) * h / size, 0, 1).astype(F32), "id": np.where(kept & (stone > 0), ident, 0).astype(U32),
            "stone": stone.astype(F32), "hole": hole.astype(F32)}
