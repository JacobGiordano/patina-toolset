"""numpy reference for broken_plates (patina/tex/wgsl/pattern/broken_plates.wgsl): broken plates that lie over each other, from large to small.

Layered rock, slate, bark, scaling rust and old coats of paint are all built the same way: plates of every size, each thick where it
broke off and running out into the surface behind it. Seen in cross-section a scanned rock face is a row of saw teeth: a slow rise, then
a drop on one side. A plate with an edge all round would look like a cut-out, so only paint and rust (``tilt`` 0) get that.

One pass per size, each half as large as the one before (``sizes``, host, shared with the node). A pass has a loose grid with a few
candidates per cell. Every plate
- faces its own way (``angle``, ``stray``) and is ``stretch`` times as long as it is deep;
- has a torn outline: seven straight breaks at random angles, corners broken off, in space that is bent at the size of the plate and
  frayed below it (``ragged``);
- rises towards its broken edge (``tilt``) and drops there, steeply in one place, worn down in the next (``worn``);
- lies on one larger plate and thins out where that ends: its number must be the same under the texel and under the middle of the plate,
  and every pass hands on how far it is to the border of the plate on top (room);
- or broke out instead and left a hollow (``scars``), the smaller sizes only,
  no deeper than the plate it lay on; such a break runs on over the line where two plates meet.
Where two of one size overlap, the higher one is seen. Under a crisp edge there is a narrow dark slit (gap).

Heights are in thicknesses of the largest plates; the node returns (h + 0.6) / 2.2. A plate of half the size is 0.55 times as thick.
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise, smooth

F32, U32 = np.float32, np.uint32
TAU, ONE, HALF = F32(6.2831853), F32(1), F32(0.5)


def sizes(size: float, smallest: float, stretch: float, amount: float, small: float, W: int) -> list[dict]:
    """The numbers of each pass, from the largest plates to the smallest. Lengths in tile widths. The longest plate stays under half a tile."""
    out, first, r, k = [], 1, size, 0
    while not k or (r >= 0.999 * smallest and r * W > 1.5):
        long = min(math.sqrt(stretch), 0.42 / r)
        n = max(int(1.0 / (1.22 * r * long)), 2)
        tries = min(max(round(1.5 / (n * n * 2.6 * r * r)), 1), 16)
        fade = min(max((r * W - 1.5) / 2.5, 0.0), 1.0)                       # plates of a texel or two sink into the surface
        out.append({"radius": r, "thick": fade * (r / size) ** 0.85, "long": long, "cells": n, "waves": max(round(0.35 / r), 1), "tries": tries,
                    "first": first, "level": k, "share": amount * (1 - (1 - small) * min(k / 3, 1))})
        first += n * n * tries
        r, k = r / 2, k + 1
    return out


def _u(h, c):
    return rng.u01(rng.hash2(h, U32(c), U32(0))).astype(F32)


def _clip(x, lo, hi):
    return np.clip(x, F32(lo), F32(hi))


def _pass(state, ident, L: dict, p: dict, s, U, V, size):
    w, hgt = size
    W, r, n, f = F32(w), F32(L["radius"]), L["cells"], L["waves"]
    nf, ks = F32(n), rng.hash_seed(s, U32(10 + L["level"]))
    worn, ragged, tilt, stray, share, long, thick, angle, patchy = (F32(x) for x in (
        p["worn"], p["ragged"], p["tilt"], p["stray"], L["share"], L["long"], L["thick"], math.radians(p["angle"]), p["patchy"] if L["level"] else 0))
    scars = F32(p["scars"] if L["level"] else 0)

    def field(key, cells, octaves, gain):
        return noise(rng.hash_seed(ks, U32(key)), U, V, cells, W, octaves, F32(gain))

    ax = U + r * (F32(0.80) * field(80, 2 * f, 2, 0.5) + F32(0.40) * ragged * field(82, 8 * f, 7, 0.5))
    ay = V + r * (F32(0.80) * field(81, 2 * f, 2, 0.5) + F32(0.40) * ragged * field(83, 8 * f, 7, 0.5))
    edge, swell = field(84, 3 * f, 4, 0.55), field(85, f, 4, 0.5)
    cx, cy = np.floor(ax * nf).astype(np.int64), np.floor(ay * nf).astype(np.int64)
    blunt, m = F32(0.10) + F32(0.4) * worn, F32(0.02) + HALF * worn
    was_h, was_lip, was_scar, was_room, was_gap, stock, was_outer = state
    thin = smooth(0, max(2.0 / w, 0.15 * float(r)), was_room)
    keep = smooth(0, 2.0 / w, was_outer)
    room, outer = was_room.copy(), was_outer.copy()
    zero, none = np.zeros(U.shape, F32), np.zeros(U.shape, U32)
    slit, up_id, down_id = zero.copy(), none.copy(), none.copy()
    (up, up_lip, up_next, up_room), (down, down_lip, down_next, down_room) = ([zero.copy() for _ in range(4)] for _ in range(2))
    near_cells = (-1, 0, 1) if n > 2 else (-1, 0)                         # two cells per tile: the one on the right is the one on the left
    for gy in near_cells:
        for gx in near_cells:
            qx, qy = np.mod(cx + gx, n), np.mod(cy + gy, n)
            for k in range(L["tries"]):
                # the texels each step still needs, as the shader's early exits
                h = rng.hash2(rng.hash_seed(ks, U32(200 + k)), qx.astype(U32), qy.astype(U32))
                ox, oy = (qx.astype(F32) + _u(h, 0)) / nf, (qy.astype(F32) + _u(h, 1)) / nf
                dx, dy = ax - ox, ay - oy
                dx, dy = dx - np.floor(dx + HALF), dy - np.floor(dy + HALF)
                a = angle + stray * TAU * (_u(h, 2) - HALF)
                own, e = r * (F32(0.65) + F32(0.35) * _u(h, 3)), long * (F32(0.8) + F32(0.2) * _u(h, 5))
                x, y = (dx * np.cos(a) - dy * np.sin(a)) / own * e, (dy * np.cos(a) + dx * np.sin(a)) / own / e
                at = np.nonzero(x * x + y * y < F32(1.44))
                if not len(at[0]):
                    continue
                h, x, y, ox, oy, own, e = h[at], x[at], y[at], ox[at], oy[at], own[at], e[at]
                gather = F32(1.7) * smooth(-0.12, 0.16, noise(rng.hash_seed(s, U32(7)), ox, oy, 3, W, 4, F32(0.55)))
                many = share * (ONE + (gather - ONE) * patchy)
                tx, ty = np.minimum((ox * F32(w)).astype(np.int64), w - 1), np.minimum((oy * F32(hgt)).astype(np.int64), hgt - 1)
                scar = _u(h, 8) < scars
                on = np.nonzero((_u(h, 9) < many) & (scar | (ident[ty, tx] == ident[at])))[0]
                if not len(on):
                    continue
                at, h, x, y, own, e, scar = (at[0][on], at[1][on]), h[on], x[on], y[on], own[on], e[on], scar[on]
                inside = np.full(x.shape, 9, F32)
                for j in range(7):
                    th = TAU / F32(7) * (F32(j) + F32(0.7) * (_u(h, 20 + j) - HALF))
                    line = F32(0.72) + F32(0.33) * _u(h, 30 + j) - x * np.cos(th) - y * np.sin(th)
                    near = np.maximum(blunt - np.abs(inside - line), 0) / blunt
                    inside = np.minimum(inside, line) - near * near * blunt * F32(0.25)
                crisp = _u(h, 6)
                steep = (F32(1.2) + F32(14) * crisp * crisp) * (ONE - F32(0.8) * worn) * _clip(ONE + F32(3.5) * edge[at], 0.2, 2.5)
                drop = np.minimum(steep, own * W / (F32(1.5) * e))
                rise = ONE - tilt * (HALF - HALF * _clip(x / F32(0.85), -1, 1))
                top, side = rise * (ONE + F32(0.8) * swell[at]), drop * inside
                num = (U32(L["first"]) + ((qy[at] * n + qx[at]) * L["tries"] + k).astype(U32)).astype(U32)
                out = inside <= 0
                t = np.where(scar, keep[at], thin[at]) * thick * (F32(0.45) + F32(0.75) * _u(h, 7))
                room[at] = np.where(out, np.minimum(room[at], -inside * own), room[at])
                outer[at] = np.where(out & ~scar, np.minimum(outer[at], -inside * own), outer[at])
                under = t * rise * smooth(3, 9, steep) * np.minimum(F32(0.05) * own * W, 1) * smooth(0, 1.5, -inside * own * W) * (ONE - smooth(0, 0.05, -inside))
                slit[at] = np.where(out & ~scar, np.maximum(slit[at], under), slit[at])
                g = np.maximum(m - np.abs(top - side), 0) / m
                z = np.where(out, 0, t * np.maximum(np.minimum(top, side) - g * g * m * F32(0.25), 0)).astype(F32)
                tail = ~out & (z <= 0)                                                       # run out to nothing: a border as well
                room[at] = np.where(tail, 0, room[at])
                outer[at] = np.where(tail & ~scar, 0, outer[at])
                lip = smooth(0, 0.25, top - side)
                for kind, height, number, face, second, space in ((scar, down, down_id, down_lip, down_next, down_room), (~scar, up, up_id, up_lip, up_next, up_room)):
                    more = kind & (z > height[at])
                    second[at] = np.where(more, height[at], np.where(kind & ~out, np.maximum(second[at], z), second[at]))
                    q = np.nonzero(more)[0]
                    i = (at[0][q], at[1][q])
                    height[i], number[i], face[i], space[i] = z[q], num[q], lip[q], (inside * own)[q]
    down = np.minimum(down, F32(0.9) * stock)                             # a hollow goes no deeper than the plate it broke out of
    slit = slit * (ONE - smooth(0, 0.08 * L["thick"], up))                  # none where the plate that breaks off is itself covered
    on_top, hollow = up > 0, (up <= 0) & (down > 0)
    open_ = ONE - smooth(0, 0.3 * L["thick"], up)                              # over a hollow: its edge goes down into it
    height = np.where(on_top, was_h + up - open_ * (down + F32(0.35) * slit), np.where(hollow, was_h - down, was_h) - F32(0.35) * slit)
    gap = np.where(on_top, 0, np.maximum(was_gap, np.minimum(slit * F32(3), 1)))
    up_room = np.minimum(was_room, np.minimum(up_room, (up - up_next) / thick * r))
    down_room = np.minimum(room, np.minimum(down_room, (down - down_next) / thick * r))
    return (height.astype(F32), np.where(on_top, up_lip, np.where(hollow, down_lip, was_lip)), np.where(on_top, 0, np.where(hollow, 1, was_scar)).astype(F32),
            np.where(on_top, up_room, np.where(hollow, down_room, room)).astype(F32),
            gap.astype(F32), np.where(on_top, up, np.where(hollow, stock - down, stock)).astype(F32),
            np.where(on_top, 1, outer).astype(F32)), np.where(on_top, up_id, np.where(hollow, down_id, ident))


def broken_plates(ctx, inputs, params):
    w, h = ctx.size
    p, s = params, rng.hash_seed(U32(ctx.seed), U32(params["seed"]))
    u, v = (np.arange(w, dtype=F32) + HALF) / F32(w), (np.arange(h, dtype=F32) + HALF) / F32(h)
    V, U = np.meshgrid(v, u, indexing="ij")
    state, ident = tuple(np.full((h, w), x, F32) for x in (0, 0, 0, 1, 0, 1, 1)), np.zeros((h, w), U32)
    for level in sizes(p["size"] / w, p["smallest"] / w, p["stretch"], p["amount"], p["small"], w):
        state, ident = _pass(state, ident, level, p, s, U, V, (w, h))
    height, lip, scar, _, gap, _, _ = state
    return {"height": np.clip((height + F32(0.6)) / F32(2.2), 0, 1), "id": ident, "lip": np.clip(lip, 0, 1), "scar": scar, "gap": np.clip(gap, 0, 1)}
