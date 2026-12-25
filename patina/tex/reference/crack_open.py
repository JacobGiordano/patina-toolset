"""numpy reference for crack_open (patina/tex/wgsl/filter/crack_seed.wgsl, crack_bend.wgsl, crack_open.wgsl): drawn lines become real cracks.

1. seed: every texel near the top of a line is a seed of the distance field (jump flooding, reference/jfa.py); how bright the line is there says how
   wide it opens.
2. bend: the distance is read through noise bent at every size (``crooked``), so a smooth curve or a straight line wanders. A crack narrows to
   nothing at a free end: there all of the line lies to one side, so a blur of it has a slope (``taper``).
3. open: the crack opens and closes along its way (``rough``); whole crumbs of two sizes break out of its edges, each with a floor that slants its
   own way; side cracks run along the borders between pieces about ``reach`` wide, hairlines along the borders of smaller pieces inside each, both
   the thinner the farther from the crack, and in some places not at all.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.aggregate import _at, grid, per_tile
from patina.tex.reference.blur import blur_field
from patina.tex.reference.fractal import noise
from patina.tex.reference.jfa import jfa_seeds
from patina.tex.reference.spatial import roll_get, wrap_delta

F32, U32, ONE, HALF = np.float32, np.uint32, np.float32(1), np.float32(0.5)


def _mod(c, n):
    return np.mod(c, n).astype(U32)


def _point(key, cx, cy, n):
    h = rng.hash2(key, _mod(cx, n), _mod(cy, n))
    return ((cx.astype(F32) + HALF + F32(0.86) * (rng.u01(h) - HALF)).astype(F32),
            (cy.astype(F32) + HALF + F32(0.86) * (rng.u01(rng.lowbias32(h)) - HALF)).astype(F32))


def _nearest(key, x, y, n):
    """The cell and the place of the nearest point."""
    cx, cy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    best, mx, my, ax, ay = np.full(x.shape, F32(1e9)), cx, cy, x, y
    for gy in (-1, 0, 1):
        for gx in (-1, 0, 1):
            qx, qy = _point(key, cx + gx, cy + gy, n)
            ex, ey = qx - x, qy - y
            d = ex * ex + ey * ey
            on = d < best
            best, mx, my, ax, ay = (np.where(on, a, b) for a, b in ((d, best), (cx + gx, mx), (cy + gy, my), (qx, ax), (qy, ay)))
    return mx, my, ax, ay


def _net(key, x, y, n, share):
    mx, my, ax, ay = _nearest(key, x, y, n)
    a = _mod(my, n) * U32(n) + _mod(mx, n)
    far, own = np.full(x.shape, F32(9)), np.zeros(x.shape, F32)
    for gy in range(-2, 3):
        for gx in range(-2, 3):
            if gx == 0 and gy == 0:
                continue
            qx, qy = _point(key, mx + gx, my + gy, n)
            ex, ey = qx - ax, qy - ay
            d = ((HALF * (ax + qx) - x) * ex + (HALF * (ay + qy) - y) * ey) / np.maximum(np.sqrt(ex * ex + ey * ey), F32(1e-6))
            b = _mod(my + gy, n) * U32(n) + _mod(mx + gx, n)
            u = rng.u01(rng.hash3(key, np.minimum(a, b), np.maximum(a, b), U32(7)))
            on = (d < far) & (u < share)
            far, own = np.where(on, d, far).astype(F32), np.where(on, u / share, own).astype(F32)
    return far, own, a


def _crumb(key, U, V, size, eager, bent, wide, width, W):
    n = int(min(max(int(F32(W / size + HALF)), 4), 2048))
    x = (U * F32(n) + F32(0.55) * noise(rng.hash_seed(key, 1), U, V, n, W, 6, 0.65)).astype(F32)
    y = (V * F32(n) + F32(0.55) * noise(rng.hash_seed(key, 2), U, V, n, W, 6, 0.65)).astype(F32)
    mx, my, ax, ay = _nearest(key, x, y, n)
    own = rng.hash3(key, _mod(mx, n), _mod(my, n), U32(3))
    px, py = np.floor(ax / F32(n) * W), np.floor(ay / F32(n) * F32(U.shape[0]))
    near, w, u = _at(bent, px, py), _at(wide, px, py), rng.u01(own)
    far = size * w * (F32(0.15) + F32(1.9) * eager * u * u)
    a = F32(6.2831853) * rng.u01(rng.hash2(own, U32(1), U32(0)))
    slant = np.cos(a) * (x - ax) + np.sin(a) * (y - ay)
    deep = np.clip(F32(0.25) + F32(0.55) * rng.u01(rng.hash2(own, U32(2), U32(0))) + F32(0.7) * slant, F32(0.08), ONE)
    return np.where(near - HALF - HALF * width * w >= far, F32(0), deep).astype(F32)


def _line(d, hw):
    return np.clip(np.maximum(hw, HALF) + HALF - d, 0, 1) * np.clip(F32(2) * hw, 0, 1)


def _bend(line, p, key, U, V, size):
    w, h = size
    W = F32(w)
    top = line
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            top = np.maximum(top, roll_get(line, dy, dx))
    top = np.clip(top, 0, 1)
    sy, sx = jfa_seeds(((line >= F32(0.08)) & (line >= HALF * top)).astype(F32), "on")
    s_far = max(0.5 * p["taper"], 1.0)
    far = blur_field(line, s_far)
    gx, gy = HALF * (roll_get(far, 0, 1) - roll_get(far, 0, -1)), HALF * (roll_get(far, 1, 0) - roll_get(far, -1, 0))
    end = np.clip(F32(1.25) - F32(1.6) * np.sqrt(gx * gx + gy * gy) * F32(s_far) / np.maximum(far, F32(1e-6)), 0, 1)
    much = W * F32(0.085) * F32(p["crooked"])
    Y, X = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    qx = (X.astype(F32) + HALF + much * noise(rng.hash_seed(key, 1), U, V, 16, W, 9, 0.54)).astype(F32)
    qy = (Y.astype(F32) + HALF + much * noise(rng.hash_seed(key, 2), U, V, 16, W, 9, 0.54)).astype(F32)
    ix, iy = np.floor(qx), np.floor(qy)
    hx, hy = np.mod(ix.astype(np.int64), w), np.mod(iy.astype(np.int64), h)
    cx, cy = sx[hy, hx], sy[hy, hx]
    vx = wrap_delta(cx - hx, w).astype(F32) - (qx - ix - HALF)
    vy = wrap_delta(cy - hy, h).astype(F32) - (qy - iy - HALF)
    ok = cx >= 0
    return (np.where(ok, np.sqrt(vx * vx + vy * vy), F32(1e4)).astype(F32),
            np.where(ok, top[cy, cx] * end[cy, cx], 0).astype(F32))


def crack_open(ctx, inputs, p):
    w, _ = ctx.size
    W, (U, V) = F32(w), grid(ctx.size)
    key, k = rng.hash_seed(ctx.seed, p["seed"]), F32(2) * F32(p["rough"])
    width, reach, crumb, web, crooked = (F32(p[n]) for n in ("width", "reach", "crumb", "web", "crooked"))
    ax, ay = _bend(np.asarray(inputs["line"], F32), p, key, U, V, ctx.size)

    def fr(s, f, octaves, gain):
        return noise(rng.hash_seed(key, s), U, V, f, W, octaves, gain)

    gx, gy = HALF * (roll_get(ax, 0, 1) - roll_get(ax, 0, -1)), HALF * (roll_get(ax, 1, 0) - roll_get(ax, -1, 0))
    d0 = np.maximum(ax - HALF, 0) / (ONE + (np.clip(np.sqrt(gx * gx + gy * gy), F32(0.4), F32(2)) - ONE) * np.clip(F32(2) - ax / (F32(2) * width + F32(2)), 0, 1))
    gape = np.maximum(ONE + F32(2.6) * k * fr(3, per_tile(F32(0.06) * W / max(width, ONE), 6, 256), 6, 0.7), F32(0.12))
    hw = HALF * width * ay * gape
    open_ = _line(d0, hw)
    deep = open_ * np.clip(F32(0.35) + F32(0.65) * (hw + HALF - d0) / max(F32(0.35) * width, HALF), 0, 1)
    worn = fr(4, 24, 5, 0.65)
    chip = np.zeros(U.shape, F32)
    if crumb > 0.5 and k > 0:
        eager = k * np.maximum(F32(0.4) + F32(1.6) * worn, 0)
        chip = np.where(ay > 0, np.maximum(_crumb(rng.hash_seed(key, 7), U, V, crumb, eager, ax, ay, width, W),
                                           F32(0.6) * _crumb(rng.hash_seed(key, 8), U, V, max(F32(0.4) * crumb, ONE), eager, ax, ay, width, W)), F32(0))
    dist = d0 - hw
    tired = web * (ONE if inputs.get("where") is None else np.clip(np.asarray(inputs["where"], F32), 0, 1))
    tired = np.broadcast_to(tired, U.shape).astype(F32)
    if np.any(tired > 0):
        n1 = int(min(max(int(F32(F32(0.62) * W / reach + HALF)), 3), 128))
        n2 = 3 * n1
        gate = np.clip(F32(1.15) - ax / reach * (F32(2) - F32(1.1) * tired) + F32(1.5) * worn - F32(0.9) * (ONE - tired), 0, 1)
        amp = F32(0.18) + F32(0.54) * crooked
        kx, ky = fr(9, 2 * n1, 7, 0.52) * amp, fr(10, 2 * n1, 7, 0.52) * amp
        f1, own1, z1 = _net(rng.hash_seed(key, 11), U * F32(n1) + kx, V * F32(n1) + ky, n1, F32(0.62))
        f2, own2, _ = _net(rng.hash_seed(rng.hash_seed(key, 12), z1), U * F32(n2) + F32(2.2) * kx, V * F32(n2) + F32(2.2) * ky, n2, F32(0.15) + F32(0.4) * tired)
        w1 = HALF * width * (F32(0.35) + F32(0.75) * own1) * gate * gape
        w2 = HALF * width * (F32(0.25) + F32(0.50) * own2) * np.clip(F32(1.6) * gate - F32(0.6), 0, 1) * gape
        d1, d2 = f1 * W / F32(n1), f2 * W / F32(n2)
        on, side = tired > 0, np.maximum(_line(d1, w1), _line(d2, w2))
        open_, deep = np.where(on, np.maximum(open_, side), open_), np.where(on, np.maximum(deep, F32(0.6) * side), deep)
        dist = np.where(on, np.minimum(dist, np.minimum(d1, d2) + HALF * reach * (ONE - gate) / np.maximum(gate, F32(1e-3))), dist)
    dist = np.maximum(dist, 0)
    edge = crumb + width
    loose = np.clip((F32(0.95) * np.exp(-dist / (F32(0.7) * edge + HALF)) + F32(0.45) * np.exp(-dist / (F32(3) * edge + HALF)) * np.clip(F32(0.3) + F32(3) * worn, 0, 1))
                    * min(k, F32(1.5)), 0, 1) * np.clip(ay * F32(4), 0, 1)
    grit = fr(13, per_tile(W / max(crumb, F32(4)), 4, 512), 7, 0.75)
    top = F32(0.85) - F32(0.04) * np.exp(-dist / (F32(0.6) * edge + HALF))
    bed = top - F32(0.28) * chip * (F32(0.8) + F32(1.2) * k * grit)
    bottom = np.clip(F32(0.10) + HALF * k * grit, 0, F32(0.4))
    out = {"open": open_, "chip": chip, "gone": np.maximum(np.minimum(F32(2.5) * open_, ONE), F32(0.5) * loose),
           "height": np.clip(bed + (np.minimum(bottom, bed) - bed) * deep, 0, 1), "dist": np.clip(dist / W, 0, HALF)}
    return {n: v.astype(F32) for n, v in out.items()}
