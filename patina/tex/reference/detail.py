"""Small features of mineral surfaces, shared by masonry and fine_detail: round holes, bumps, hairline cracks and noise that
is as strong at every size. Mirror of patina/tex/wgsl/lib/detail.wgsl."""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise, octave

F32 = np.float32
U32 = np.uint32
PI = F32(np.pi)
BEND = F32(0.22)             # how far a crack strays from its straight line, cells


def holes(key, U, V, n, share, W):
    """(depth in cells, mask 0..1) of torn holes of every size, most of them small: one candidate per cell of an n x n lattice, there
    if its number is below ``share`` (0..1). None is round: lobes and bays, some long, the floor deeper on one side."""
    n = int(n)
    bu, bv = noise(rng.hash_seed(key, 91), U, V, n * 2, W, 5, 0.55), noise(rng.hash_seed(key, 92), U, V, n * 2, W, 5, 0.55)
    X, Y = (U * F32(n) + F32(0.35) * bu).astype(F32), (V * F32(n) + F32(0.35) * bv).astype(F32)
    IX, IY = np.floor(X).astype(np.int64), np.floor(Y).astype(np.int64)
    fx, fy = (X - IX).astype(F32), (Y - IY).astype(F32)
    depth, mask = np.zeros(U.shape, F32), np.zeros(U.shape, F32)
    for gy in range(-1, 2):
        for gx in range(-1, 2):
            h = rng.hash2(key, np.mod(IX + gx, n).astype(U32), np.mod(IY + gy, n).astype(U32))
            a, b, c, d, e, f, g = (rng.u01(rng.hash2(h, U32(k), U32(0))) for k in range(7))
            rad = F32(0.08) + F32(0.38) * c * c * c * c
            dx, dy = (F32(gx) + a - fx).astype(F32), (F32(gy) + b - fy).astype(F32)
            cs, sn = np.cos(PI * e).astype(F32), np.sin(PI * e).astype(F32)
            px, py = ((cs * dx + sn * dy) / (F32(1) + F32(0.9) * f * f)).astype(F32), (cs * dy - sn * dx).astype(F32)
            ph = (np.arctan2(py, px) + F32(2) * PI * g).astype(F32)
            lobes = F32(1) + F32(0.22) * np.sin(F32(2) * ph + F32(1)) + F32(0.16) * np.sin(F32(3) * ph) + F32(0.10) * np.sin(F32(5) * ph + F32(2))
            t = np.where(d < share, np.clip((F32(1) - np.sqrt(px * px + py * py) / (rad * lobes)) * F32(2.2), 0, 1), F32(0)).astype(F32)
            depth = np.maximum(depth, t * (F32(0.7) + F32(0.3) * np.clip(px / rad, -1, 1)) * rad).astype(F32)
            mask = np.maximum(mask, np.clip(t * F32(2), 0, 1)).astype(F32)
    return depth, mask


def flakes(key, U, V, n, rare, W):
    """How much of an edge has broken away, 0..1: angular pieces (nearest of one jittered point per cell), each with its own loss, most of
    them little (``rare``: the higher, the fewer have lost much), more on one side than on the other."""
    n = int(n)
    X = (U * F32(n) + F32(0.30) * noise(rng.hash_seed(key, 91), U, V, n * 2, W, 4, 0.6)).astype(F32)
    Y = (V * F32(n) + F32(0.30) * noise(rng.hash_seed(key, 92), U, V, n * 2, W, 4, 0.6)).astype(F32)
    IX, IY = np.floor(X).astype(np.int64), np.floor(Y).astype(np.int64)
    fx, fy = (X - IX).astype(F32), (Y - IY).astype(F32)
    near, ax, ay, own = np.full(U.shape, F32(1e9)), np.zeros(U.shape, F32), np.zeros(U.shape, F32), np.zeros(U.shape, U32)
    for gy in range(-1, 2):
        for gx in range(-1, 2):
            h = rng.hash2(key, np.mod(IX + gx, n).astype(U32), np.mod(IY + gy, n).astype(U32))
            dx = (fx - (F32(gx) + F32(0.1) + F32(0.8) * rng.u01(rng.hash2(h, U32(0), U32(0))))).astype(F32)
            dy = (fy - (F32(gy) + F32(0.1) + F32(0.8) * rng.u01(rng.hash2(h, U32(1), U32(0))))).astype(F32)
            d = dx * dx + dy * dy
            t = d < near
            near, ax, ay, own = np.where(t, d, near), np.where(t, dx, ax), np.where(t, dy, ay), np.where(t, h, own).astype(U32)
    u = [rng.u01(rng.hash2(own, U32(k), U32(0))) for k in (2, 3, 4)]
    ang = F32(2) * PI * u[0]
    lost = np.maximum(u[1], F32(1e-6)) ** F32(rare)
    return np.clip(lost * (F32(1) + (F32(0.8) + F32(2.4) * u[2]) * (np.cos(ang) * ax + np.sin(ang) * ay)), 0, 1).astype(F32)


def piece(key, U, V, n, W):
    """(looseness 0..1, hash of the piece): the surface falls into crooked angular pieces (nearest of one jittered point per cell,
    n = (nx, ny) cells), each with a value of its own, larger on one side than on the other."""
    nx, ny = int(n[0]), int(n[1])
    fine = (2 * nx, 2 * ny)
    X = (U * F32(nx) + F32(0.42) * noise(rng.hash_seed(key, 91), U, V, fine, W, 6, 0.62)).astype(F32)
    Y = (V * F32(ny) + F32(0.42) * noise(rng.hash_seed(key, 92), U, V, fine, W, 6, 0.62)).astype(F32)
    IX, IY = np.floor(X).astype(np.int64), np.floor(Y).astype(np.int64)
    fx, fy = (X - IX).astype(F32), (Y - IY).astype(F32)
    near, ax, ay, own = np.full(U.shape, F32(1e9)), np.zeros(U.shape, F32), np.zeros(U.shape, F32), np.zeros(U.shape, U32)
    for gy in range(-1, 2):
        for gx in range(-1, 2):
            h = rng.hash2(key, np.mod(IX + gx, nx).astype(U32), np.mod(IY + gy, ny).astype(U32))
            dx = (fx - (F32(gx) + F32(0.1) + F32(0.8) * rng.u01(rng.hash2(h, U32(0), U32(0))))).astype(F32)
            dy = (fy - (F32(gy) + F32(0.1) + F32(0.8) * rng.u01(rng.hash2(h, U32(1), U32(0))))).astype(F32)
            d = dx * dx + dy * dy
            t = d < near
            near, ax, ay, own = np.where(t, d, near), np.where(t, dx, ax), np.where(t, dy, ay), np.where(t, h, own).astype(U32)
    ang = F32(2) * PI * rng.u01(rng.hash2(own, U32(2), U32(0)))
    return (rng.u01(rng.hash2(own, U32(3), U32(0))) + F32(0.7) * (np.cos(ang) * ax + np.sin(ang) * ay)).astype(F32), own


def bumps(key, U, V, n, share, W):
    """(height in cells, mask 0..1) of lumps of every size, most of them small: sand grains, blisters, small stones. As
    ``holes``, but domes with a soft foot, none of them round, one smaller than a texel drawn a texel wide and as much fainter; the mask of some is strong, of others faint."""
    n = int(n)
    bu, bv = noise(rng.hash_seed(key, 91), U, V, n * 2, W, 2, 0.5), noise(rng.hash_seed(key, 92), U, V, n * 2, W, 2, 0.5)
    X, Y = (U * F32(n) + F32(0.2) * bu).astype(F32), (V * F32(n) + F32(0.2) * bv).astype(F32)
    IX, IY = np.floor(X).astype(np.int64), np.floor(Y).astype(np.int64)
    fx, fy = (X - IX).astype(F32), (Y - IY).astype(F32)
    height, mask = np.zeros(U.shape, F32), np.zeros(U.shape, F32)
    for gy in range(-1, 2):
        for gx in range(-1, 2):
            h = rng.hash2(key, np.mod(IX + gx, n).astype(U32), np.mod(IY + gy, n).astype(U32))
            a, b, c, d = (rng.u01(rng.hash2(h, U32(k), U32(0))) for k in range(4))
            real = F32(0.12) + F32(0.40) * c * c * c
            rad = np.maximum(real, F32(n) / F32(W))
            faint = (real / rad) * (real / rad)
            dx, dy = (F32(gx) + a - fx).astype(F32), (F32(gy) + b - fy).astype(F32)
            turn, long = F32(2) * PI * rng.u01(rng.hash2(h, U32(5), U32(0))), rng.u01(rng.hash2(h, U32(6), U32(0)))
            cs, sn = np.cos(turn).astype(F32), np.sin(turn).astype(F32)
            qx, qy = ((cs * dx + sn * dy) / (F32(1) + F32(0.7) * long)).astype(F32), (cs * dy - sn * dx).astype(F32)
            ph = (np.arctan2(qy, qx) + turn).astype(F32)
            reach = rad * (F32(1) + F32(0.16) * np.sin(F32(2) * ph + F32(1)) + F32(0.13) * np.sin(F32(3) * ph) + F32(0.08) * np.sin(F32(5) * ph + F32(2)))
            t = np.where(d < share, np.maximum(F32(1) - (qx * qx + qy * qy) / (reach * reach), 0), F32(0)).astype(F32)
            height = np.maximum(height, faint * (t * t * (F32(2) - t) * real)).astype(F32)
            mask = np.maximum(mask, faint * np.clip(t * F32(1.8), 0, 1) * (F32(0.35) + F32(0.65) * rng.u01(rng.hash2(h, U32(4), U32(0))))).astype(F32)
    return height, mask


def kink(h, c, t, n, cell):
    """A broken line through random points, about +-0.5: n straight pieces over t = 0..1, each broken again and again down to the
    texel (``cell`` texels are 1). h: hash per crack, c: which of its lines."""
    out, a = np.zeros(t.shape, F32), F32(1)
    for o in range(6):
        m = n << o
        if m > 0.5 * cell:
            break
        k = rng.hash2(h, U32(c + o), U32(0))
        x = (t * F32(m)).astype(F32)
        i = np.floor(x)
        p, q = (rng.u01(rng.hash2(k, (i.astype(np.int64) + d).astype(U32), U32(5))) for d in (0, 1))
        out = (out + a * (p + (q - p) * (x - i) - F32(0.5))).astype(F32)
        a = a * F32(0.55)
    return out


def hairline(key, U, V, n, share, width, W):
    """Hairline cracks: one candidate per cell of an n x n lattice, there if its number is below ``share``. Each starts blunt, runs on
    with kinks for up to a cell, thins out to nothing, and two of three fork. ``width`` in texels at the widest. Thinner than a texel:
    as much fainter as it is thinner, so a small render shows the same amount of crack."""
    n = max(int(n), 3)                                         # with fewer cells a crack would meet itself over the border
    X, Y = (U * F32(n)).astype(F32), (V * F32(n)).astype(F32)
    IX, IY = np.floor(X).astype(np.int64), np.floor(Y).astype(np.int64)
    fx, fy = (X - IX).astype(F32), (Y - IY).astype(F32)
    cell, one = F32(W) / F32(n), F32(1)
    best = np.zeros(U.shape, F32)
    for gy in range(-1, 2):
        for gx in range(-1, 2):
            h = rng.hash2(key, np.mod(IX + gx, n).astype(U32), np.mod(IY + gy, n).astype(U32))
            u = [rng.u01(rng.hash2(h, U32(k), U32(0))) for k in range(10)]
            on = u[0] < share
            ox, oy = (fx - F32(gx) - u[1]).astype(F32), (fy - F32(gy) - u[2]).astype(F32)
            ang, run = F32(2) * PI * u[3], F32(0.35) + F32(0.5) * u[4] * u[4]
            wide = F32(0.45) + F32(0.9) * rng.u01(rng.hash2(h, U32(40), U32(0)))
            for fork in (0, 1):
                start = F32(0)
                if fork:
                    at = run * (F32(0.25) + F32(0.4) * u[5])
                    off = BEND * kink(h, 10, at, 5, cell)
                    cs, sn = np.cos(ang).astype(F32), np.sin(ang).astype(F32)
                    ox, oy = (ox - (cs * at - sn * off)).astype(F32), (oy - (sn * at + cs * off)).astype(F32)
                    ang = (ang + np.where(u[6] < 0.5, -one, one) * (F32(0.45) + F32(0.6) * u[7])).astype(F32)
                    run = ((run - at) * (F32(0.3) + F32(0.6) * u[8])).astype(F32)
                    wide = wide * np.where(u[9] < 0.65, F32(0.7), F32(0))
                    start = kink(h, 30, np.zeros(U.shape, F32), 5, cell)
                cs, sn = np.cos(ang).astype(F32), np.sin(ang).astype(F32)
                t, v = (cs * ox + sn * oy).astype(F32), (cs * oy - sn * ox).astype(F32)
                z, z2 = kink(h, 10 + 20 * fork, t, 5, cell), kink(h, 10 + 20 * fork, (t + one / cell).astype(F32), 5, cell)
                g = BEND * (z2 - z) * cell
                d = np.abs(v - BEND * (z - start)) / np.sqrt(one + np.minimum(g * g, F32(9))) * cell
                q = np.clip(t / run, 0, 1)
                w = (F32(width) * wide * np.sqrt(one - q) * np.minimum(q * F32(8) + F32(0.3), one)
                     * (one + F32(1.1) * kink(h, 60 + 20 * fork, t, 9, cell))).astype(F32)
                thin = np.clip(w, 0, 1)
                line = np.clip(F32(0.5) * w + F32(0.5) - d, 0, 1) * F32(4) * thin / ((thin + one) * (thin + one))
                best = np.maximum(best, np.where(on & (t > 0) & (t < run) & (w > 0), line, F32(0))).astype(F32)
    return best


def pink(key, U, V, f, W):
    """Gradient noise with the same weight in every octave from f cells per tile down to the texel; around 0."""
    out = np.zeros(np.broadcast(U, V).shape, F32)
    for o in range(14):
        n = int(f) << o
        w = F32(np.clip(F32(2) - F32(n) / F32(W) * F32(2), 0, 1))
        if w <= 0:
            break
        out = (out + w * octave(rng.hash_seed(key, U32(o)), U, V, n, o)).astype(F32)
    return out
