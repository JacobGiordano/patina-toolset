"""numpy reference for debris (patina/tex/wgsl/pattern/debris.wgsl): sticks, split wood and chips that lie on each other.

One pass per size, in the order things fall: litter first, then larger and larger pieces, then a few small ones on top (``sizes``, host, shared
with the node). A pass has a loose grid with a few candidates per cell. Every piece
- lies its own way (``angle``, ``stray``) and is a little crooked (``bend``); both sides wander on their own and one end is thinner;
- is a round stick with a flatter side, a flat split piece (``split``) or a short, broad chip (``chips``);
- ends slanting, in splinters (``torn``);
- has slivers split off its sides, short at one end and running out along the fibres at the other, flakes lifted out of its face, and strands of
  fibres that are each broken into lengths of their own, some of them missing (``chipped``);
- changes along its length (``tint``): blotches, streaks along the fibres, one end older than the other;
- **rests on what the passes before left**: the height under nine points of its axis gives a line, and the third highest of the nine carries
  it, so it lies on the high places and bridges the hollows; of two pieces of one pass the higher one is seen;
- has fibres along its own axis, as fine in a broad chip as in a stick, each octave only as far as a texel can show it, and drying cracks that
  open in one stretch and shut in the next.

Lengths and heights are in tile widths inside; the node returns height / size, so relief = size gives true proportions.
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise, smooth

F32, U32 = np.float32, np.uint32
TAU, ONE, HALF = F32(6.2831853), F32(1), F32(0.5)


def sizes(size: float, smallest: float, wide: float, amount: float, small: float, W: int) -> list[dict]:
    """The numbers of each pass, in the order they fall: litter first, then larger and larger pieces, then a few small ones on top.
    Lengths in tile widths; radius = half the length of the longest piece of the pass."""
    radii = [min(size, 0.42)]
    while radii[-1] / 2 >= 0.999 * smallest and radii[-1] / 2 * wide * W > 0.4:
        radii.append(radii[-1] / 2)
    # numbered by size, the largest first, so that a render at another resolution, which may stop at another size, shows the same pieces
    found, first = [], 1
    for k, r in enumerate(radii):
        falls = [(k, 0.7 if k == 0 else 1.5 * (0.3 + 0.7 * small))] + ([(20 + k, 0.08 + 0.16 * small)] if 2 <= k <= 4 else [])
        for level, cover in falls:
            n = max(int(1.0 / (1.15 * r)), 2)
            want = cover * amount / (n * n * 2.4 * r * r * wide)              # 2.4 r r wide = the area of an average piece
            tries = min(max(math.ceil(want), 1), 14)
            found.append({"radius": r, "cells": n, "tries": tries, "share": min(want / tries, 1.0), "first": first, "level": level})
            first += n * n * tries
    out = sorted((x for x in found if x["level"] < 20), key=lambda x: x["radius"]) + sorted((x for x in found if x["level"] >= 20), key=lambda x: x["radius"])
    return out


def _draw(h, c):
    return rng.u01(rng.hash2(h, U32(c), U32(0))).astype(F32)


def _draws(h, c):
    """_draw with another number for every texel"""
    return rng.u01(rng.hash2(h, c, U32(0))).astype(F32)


def _smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (F32(3) - F32(2) * t)


def _grainy(k, x, y):
    """Smooth random numbers in the piece's own frame, 0..1."""
    x, y = np.asarray(x, F32), np.broadcast_to(np.asarray(y, F32), np.shape(x))
    cx, cy = np.floor(x), np.floor(y)
    fx, fy = x - cx, y - cy
    u, v = fx * fx * (F32(3) - F32(2) * fx), fy * fy * (F32(3) - F32(2) * fy)

    def corner(a, b):
        return rng.u01(rng.hash2(k, a.astype(np.int64).astype(U32), b.astype(np.int64).astype(U32))).astype(F32)

    a, b, c, d = corner(cx, cy), corner(cx + ONE, cy), corner(cx, cy + ONE), corner(cx + ONE, cy + ONE)
    return (a + (b - a) * u) * (ONE - v) + (c + (d - c) * u) * v


def _mix(a, b, t):
    return a * (ONE - t) + b * t


def _corner(k, a, b):
    whole = lambda x: np.asarray(x).astype(np.int64).astype(U32)
    return rng.u01(rng.hash2(k, whole(a), whole(b))).astype(F32)


def _length(k, strand, long, run, ragged):
    """a strand of fibres is broken into lengths of its own: a random shade for this length, and one that says if it is still there"""
    t = np.floor((long + ragged) / (F32(run) * (HALF + _corner(k, strand, 0))) + F32(40) + F32(9) * _corner(k, strand, 1))
    return _corner(k + U32(1), strand, t), _corner(k + U32(2), strand, t)


def _strands(k, sway, long, count, run, lost, px):
    """strands side by side, count to a half width: shade, broken away, the gap between two of them"""
    count = F32(count)
    x = count * sway + F32(50) + F32(1.1) * (_grainy(k, F32(0.7) * count * sway + F32(30), F32(0.24) * long + F32(60)) - HALF) \
        + F32(0.35) * (_grainy(k + U32(1), count * sway + F32(30), F32(1.3) * long + F32(60)) - HALF)
    strand = np.floor(x)
    f, soft = x - strand, np.clip(F32(1.4) * count / px, F32(0.05), HALF)
    ragged = F32(1.6) / count * _grainy(k + U32(2), F32(4) * x, F32(0.8) * long + F32(60))
    here = _length(k + U32(3), strand, long, run, ragged)
    near = _length(k + U32(3), strand + np.where(f > HALF, ONE, -ONE), long, run, ragged)
    own = ONE - HALF * (ONE - _smooth(0, soft, np.minimum(f, ONE - f)))
    a, b = (near[1] < lost).astype(F32), (here[1] < lost).astype(F32)
    return near[0] + (here[0] - near[0]) * own, a + (b - a) * own, F32(2) * (ONE - own) * np.minimum(ONE, F32(0.15) / soft)


def _pass(now, also, ident, L: dict, p: dict, density, s0, U, V, size):
    w, hgt = size
    W, r, n = F32(w), F32(L["radius"]), L["cells"]
    nf, ks = F32(n), rng.hash_seed(s0, U32(10 + L["level"]))
    full = np.array([w, hgt], F32)
    wide, bend, torn, split, chips, patchy, stray, angle, share = (F32(x) for x in (
        p["wide"], p["bend"], p["torn"], p["split"], p["chips"], p["patchy"], p["stray"], math.radians(p["angle"]), L["share"]))
    under, top = now[0], now[0].copy()                                       # what the passes before left; the highest piece so far
    out_now, out_also, out_id = [x.copy() for x in now], [x.copy() for x in also], ident.copy()
    cx, cy = np.floor(U * nf).astype(np.int64), np.floor(V * nf).astype(np.int64)
    near_cells = (-1, 0, 1) if n > 2 else (-1, 0)                         # two cells per tile: the one on the right is the one on the left
    for gy in near_cells:
        for gx in near_cells:
            qx, qy = np.mod(cx + gx, n), np.mod(cy + gy, n)
            for k in range(L["tries"]):
                # the texels each step still needs, as the shader's early exits
                h = rng.hash2(rng.hash_seed(ks, U32(200 + k)), qx.astype(U32), qy.astype(U32))
                ox, oy = (qx.astype(F32) + _draw(h, 0)) / nf, (qy.astype(F32) + _draw(h, 1)) / nf
                dx, dy = U - ox, V - oy
                dx, dy = dx - np.floor(dx + HALF), dy - np.floor(dy + HALF)
                chip = _draw(h, 4) < chips
                l = r * (F32(0.55) + F32(0.45) * _draw(h, 3)) * np.where(chip, F32(0.45), ONE)
                at = np.nonzero(dx * dx + dy * dy < F32(1.25) * l * l)
                if not len(at[0]):
                    continue
                cell = (qy[at] * n + qx[at]).astype(np.int64)
                h, ox, oy, dx, dy, chip, l = (x[at] for x in (h, ox, oy, dx, dy, chip, l))
                a = angle + stray * HALF * TAU * (_draw(h, 2) - HALF)
                ca, sa = np.cos(a), np.sin(a)
                q = (dx * ca - dy * sa) / l
                b1 = l * bend * (_draw(h, 7) - HALF) * np.where(_draw(h, 12) < F32(0.25), F32(1.4), HALF)
                b2 = l * bend * F32(0.30) * (_draw(h, 8) - HALF)
                slim = _draw(h, 5)
                half = np.where(chip, l * (F32(0.22) + F32(0.45) * slim), l * wide * (F32(0.45) + F32(1.1) * slim * slim))
                y = dx * sa + dy * ca - b1 * (ONE - q * q) - b2 * np.sin(F32(4) * q)
                kn = rng.hash2(h, U32(77), U32(1))
                slab = np.minimum(half, F32(0.75) * r * wide)
                fine, long = half / slab, q * l / slab
                side = np.where(y >= 0, U32(4), U32(3)).astype(U32)
                taper = F32(0.55) * _draw(h, 9) * (HALF + HALF * q)
                ww = half * (ONE - taper) * (F32(0.72) + F32(0.30) * _grainy(kn + side, F32(0.35) * long + F32(90), 0.5)
                                             + F32(0.14) * _grainy(kn + side, F32(1.7) * long + F32(90), 7.5))
                px = slab * W
                hurt = F32(p["chipped"]) * np.clip(px / F32(3) - HALF, 0, 1)
                run = F32(0.28) * long + F32(40) + F32(7) * _draws(h, U32(20) + side) + F32(0.35) * _grainy(kn + U32(20) + side, F32(4) * y / slab + F32(60), 0.5)
                part = np.floor(run)
                off = [rng.u01(rng.hash2(kn + U32(24) + side, part.astype(np.int64).astype(U32), U32(i))).astype(F32) for i in (1, 2)]
                ww = ww * np.where(off[0] < F32(0.6) * hurt, ONE - (F32(0.12) + HALF * off[1]) * (ONE - run + part), ONE)
                s = y / ww
                slants = [F32(1.4) * (_draw(h, 13 + i) - HALF) for i in range(2)]
                ends = []
                for i, slant in enumerate(slants):
                    ke = kn + U32(5 + i)
                    jag = F32(0.9) * _grainy(ke, F32(2.2) * s + F32(9), 0.5) + F32(0.7) * _grainy(ke, F32(7) * s + F32(29), 1.5)
                    cut = half * (F32(0.15) + torn * np.where(chip, F32(0.45), ONE) * jag + F32(0.6) * np.abs(slant) + F32(0.6) * slant * s)
                    ends.append((ONE + (-q if i == 0 else q)) * l - cut)
                to_end = np.minimum(*ends)
                gather = F32(1.9) * smooth(-0.14, 0.14, noise(rng.hash_seed(s0, U32(7)), ox, oy, 3, W, 4, F32(0.55)))
                many = share * (ONE + (gather - ONE) * patchy)
                if density is not None:
                    many = many * density[np.minimum((oy * full[1]).astype(np.int64), hgt - 1), np.minimum((ox * full[0]).astype(np.int64), w - 1)]
                on = np.nonzero((np.abs(q) < 1) & (np.abs(y) < F32(1.25) * half) & (np.abs(s) < 1) & (to_end > 0) & (_draw(h, 10) < many))[0]
                if not len(on):
                    continue
                at = (at[0][on], at[1][on])
                cell, h, ox, oy, chip, l, ca, sa, q, b1, b2, half, kn, slab, fine, long, s, to_end, hurt = (
                    x[on] for x in (cell, h, ox, oy, chip, l, ca, sa, q, b1, b2, half, kn, slab, fine, long, s, to_end, hurt))
                z, ts = [], [F32(0.23) * F32(i - 4) for i in range(9)]
                for t in ts:
                    o = b1 * (ONE - t * t) + b2 * np.sin(F32(4) * t)
                    px, py = np.floor((ox + ca * t * l + sa * o) * full[0]), np.floor((oy - sa * t * l + ca * o) * full[1])
                    z.append(under[np.mod(py.astype(np.int64), hgt), np.mod(px.astype(np.int64), w)])
                mean = sum(x / F32(9) for x in z)
                lean = np.clip(sum(x * t / F32(3.174) for x, t in zip(z, ts)), F32(-0.25) * l, F32(0.25) * l)
                third = np.sort(np.stack([x - mean - lean * t for x, t in zip(z, ts)]), axis=0)[6]
                flat, much = _draw(h, 6) < split, _draw(h, 11)
                thick = half * np.where(flat, F32(0.30) + F32(0.35) * much, F32(0.85) + F32(0.3) * much) \
                    * np.where(chip, (F32(0.55) + F32(0.45) * slab / half) * (slab / half), ONE)
                bed = mean + third + lean * q - F32(0.3) * slab + F32(0.9) * thick * _draw(h, 15)
                px = slab * W
                sway = fine * s + F32(0.22) * (_grainy(kn + U32(7), F32(0.12) * long + F32(60), 0.5) - HALF)
                s1 = _strands(kn + U32(60), sway, long, 1.6, 4.0, F32(0.30 * p["chipped"]), px)
                s2 = _strands(kn + U32(70), sway, long, 5.5, 2.2, F32(0.22 * p["chipped"]), px)
                many_, seen = F32(min(3 * p["chipped"], 1)), [np.clip(px / F32(x) - HALF, 0, 1) for x in (3.5, 11)]
                on1, on2 = (many_ * x for x in seen)
                fibre = HALF + F32(0.55) * (_grainy(kn + U32(8), F32(2.5) * sway + F32(40), (F32(0.07) + F32(0.25) * hurt) * long + F32(60)) - HALF)
                for key, f, shift, along, much in ((9, 7, 90, 0.12, 0.50), (10, 19, 250, 0.22, 0.40), (11, 47, 600, 0.5, 0.30)):
                    along = F32(along) + (F32(0.3) * hurt if key == 9 else F32(0))
                    fibre = fibre + F32(much) * (_grainy(kn + U32(key), F32(f) * sway + F32(shift), along * long + F32(60)) - HALF) \
                        * np.clip(px / F32(f) - HALF, 0, 1)
                fibre = fibre + F32(0.30) * on1 * (s1[0] - HALF) + F32(0.45) * on2 * (s2[0] - HALF) - F32(0.10) * on2 * s2[2]
                fibre = np.clip(fibre, 0, 1).astype(F32)
                apart = np.abs(_grainy(kn + U32(12), F32(0.9) * sway + F32(15), F32(0.05) * long + F32(60)) - HALF)
                open_ = smooth(0.45, 0.62, _grainy(kn + U32(13), F32(0.11) * long + F32(60), F32(0.9) * sway + F32(15)))
                c = np.clip(apart / np.maximum(F32(0.03), F32(1.3) / px), 0, 1)
                crack = (ONE - c * c * (F32(3) - F32(2) * c)) * (np.maximum(F32(0.03), F32(0.7) / px) / np.maximum(F32(0.03), F32(1.3) / px)) * open_ * np.clip(px / F32(4) - HALF, 0, 1)
                gone, lip = F32(0), F32(0)
                sharp, flaked = np.maximum(F32(0.03), F32(4) / px), np.minimum(hurt * F32(8), ONE) * np.clip(px / F32(6) - F32(0.7), 0, 1)
                shown = np.clip(px / F32(6) - F32(0.7), 0, 1)
                edge = ONE - F32(0.46) * hurt - HALF * sharp
                for j in range(2):
                    g = _grainy(kn + U32(40 + j), F32(1.3 + 1.1 * j) * sway + F32(33), F32(0.10 + 0.07 * j) * long + F32(60)) + F32(0.24) * (fibre - HALF) \
                        + F32(0.14) * np.abs(q)
                    m = _smooth(edge, edge + sharp, g)
                    gone, lip = gone + HALF * m, np.maximum(lip, _smooth(edge - np.maximum(F32(0.08), F32(4) / px), edge, g) * (ONE - m))
                gone, lip = gone * flaked + (ONE - shown) * F32(max(0.43 * p["chipped"] - 0.09, 0)), lip * flaked
                tint = np.clip(HALF + F32(0.75) * (_grainy(kn + U32(50), F32(0.33) * long + F32(60), F32(0.45) * s + F32(5)) - HALF)
                               + F32(0.55) * (_grainy(kn + U32(51), F32(0.09) * long + F32(60), F32(3.2) * sway + F32(45)) - HALF)
                               + F32(0.35) * (_draw(h, 30) - HALF) * q
                               + F32(0.3) * (_grainy(kn + U32(52), F32(1.3) * long + F32(90), F32(1.4) * sway + F32(25)) - HALF), 0, 1)
                gone = np.maximum(gone, HALF * many_ * np.maximum(_mix(F32(0.30 * p["chipped"]), s1[1], seen[0]), F32(0.6) * _mix(F32(0.22 * p["chipped"]), s2[1], seen[1])))
                crack = np.maximum(crack, F32(0.55) * on1 * s1[2] * open_)
                rim = np.clip(to_end / (F32(0.30) * slab), 0, 1)
                blunt = ONE - (ONE - rim) * (ONE - rim)
                turned = np.where(_draw(h, 18) < HALF, ONE, -ONE)
                stick = np.minimum(np.sqrt(np.maximum(ONE - s * s, 0)), ONE - HALF * _draw(h, 17) * (HALF + HALF * s * turned))
                board = np.minimum(ONE, (ONE - np.abs(s)) * F32(4) * fine) * (ONE + HALF * (_draw(h, 16) - HALF) * s)
                tall = (bed + thick * np.where(flat | chip, board, stick) * (F32(0.35) + F32(0.65) * blunt)
                        + np.minimum(slab, thick) * np.where(chip, F32(0.45), ONE) * (F32(0.24) * (fibre - HALF) - F32(0.35) * crack
                                                                                                - F32(0.55) * gone + F32(0.16) * lip + F32(0.22) * on1 * (s1[0] - HALF)
                                                                                                + F32(0.12) * on2 * (s2[0] - HALF)) * blunt).astype(F32)
                up = np.nonzero(tall > top[at])[0]
                i = (at[0][up], at[1][up])
                e = np.clip(to_end[up] / (HALF * slab[up]), 0, 1)
                top[i], out_id[i] = tall[up], (L["first"] + cell[up] * L["tries"] + k).astype(U32)
                for channel, x in zip(out_now + out_also, (tall, HALF + HALF * q, HALF + HALF * s, fibre, crack)):
                    channel[i] = x[up]
                out_also[1][i] = np.maximum(ONE - e * e * (F32(3) - F32(2) * e), F32(0.85) * np.minimum(gone[up] * F32(2), ONE))
                out_also[2][i], out_also[3][i] = l[up] / F32(p["size"] / w), tint[up]
    return out_now, out_also, out_id


def debris(ctx, inputs, params):
    w, h = ctx.size
    p, s0 = params, rng.hash_seed(U32(ctx.seed), U32(params["seed"]))
    u, v = (np.arange(w, dtype=F32) + HALF) / F32(w), (np.arange(h, dtype=F32) + HALF) / F32(h)
    V, U = np.meshgrid(v, u, indexing="ij")
    size, ground, density = F32(p["size"] / w), inputs.get("ground"), inputs.get("density")
    start = np.zeros((h, w), F32) if ground is None else np.broadcast_to(np.asarray(ground, F32), (h, w)) * size
    now, also, ident = [start] + [np.full((h, w), HALF) for _ in range(3)], [*(np.zeros((h, w), F32) for _ in range(3)), np.full((h, w), HALF)], np.zeros((h, w), U32)
    for level in sizes(p["size"] / w, p["smallest"] / w, p["wide"], p["amount"], p["small"], w):
        now, also, ident = _pass(now, also, ident, level, p, None if density is None else np.asarray(density, F32), s0, U, V, (w, h))
    return {"height": np.maximum(now[0] / size, 0), "id": ident, "cover": (ident > 0).astype(F32), "uv": np.stack([now[1], now[2]], -1),
            "grain": now[3], "crack": also[0], "end": also[1], "large": also[2], "tint": also[3]}
