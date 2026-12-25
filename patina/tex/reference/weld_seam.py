"""numpy reference for weld_seam (patina/tex/wgsl/pattern/weld_seam.wgsl): weld beads along straight seams.

Seams (host, ``seam_table``): one from ``start`` to ``end``, or, with ``panels`` = (nx, ny), one along every
cell border of tiles(count=(nx, ny), align=align). A seam whose end is a whole number of tiles from its
start (0 to 1 down or across, corner to corner) is endless: it meets itself over the tile border, with a
whole number of ripples. Any other seam has two round ends and is drawn on the torus: every copy, shifted
by whole tiles, that reaches into the tile is its own row of the table.

Table (vec4 rows): row 0 = (number of copies, halo noise cells per tile, bead noise cells, spatter cells); then per copy two rows:
(start x, start y, direction x, direction y) in tile units and (length in tile units, ripples along it,
1 when endless, the seam's number for the random streams).

Per texel and seam, with s along the seam (in ripples, p = s / spacing) and c beside it (texels):

- c moves by ``wander`` x a smooth noise of s (0.16 tile per cell): a hand's drift, not a wobble.
- Half width hw = width / 2 x (1 + width_var x (slow noise + a value per ripple)), pinched at every crease.
- Ripples: a weld is a row of round puddles, each frozen over the edge of the last one. The visible crease
  between puddle k - 1 and k is the back edge of puddle k: an arc, furthest back in the middle. So the
  ripple coordinate is q = p + 0.9 (hw / spacing) (1 - x^2), x = c / hw; crease k lies at k + 0.3 (h_k -
  1/2). Behind a crease the surface steps up on the newer puddle, then slopes gently down to the next.
- Bead height = crown (1 - x^2 / 2 - x^4 / 2) x (1 - 0.6 ripple_depth (1 - ripple)).
- toe: the undercut groove just outside the bead's edge (0.22 half widths), deeper and shallower along
  each side; it fades quickly under the edge of the bead.
- halo: heat tint and rust beside the bead: 1 at the toe, fading and gone after about halo_width, its
  outer edge broken up by three octaves of noise.
- height: the plate lies at PLATE (0.25); the bead rises from there to at most 1, the undercut cuts down
  to at most 0.

rough (k = 2 x rough; 0 = the regular bead above, a coil spring): what a hand and a dirty joint do to it.
Four fractal noises that start at the size of the bead and go on to the texel, the same for all seams:

- edge: the half width x (1 + 0.32 k n): toes run in and out, each side on its own;
- ripples: the arcs lean to one side, open and close along the seam and are crooked; creases sit up to
  0.6 instead of 0.3 ripples off, some are deep and most are shallow, puddles are broad and creases narrow;
- crown: lumps and hollows, and a scale on the metal;
- restarts: about every 9 widths the welder stopped and went on, with chance 0.75: a crater, then a lump.
- the undercut comes and goes, the halo's edge gets four more octaves.

spatter: drops of metal on the plate, one candidate per cell of 0.6 half widths, chance 0.7 spatter
exp(-0.8 t), t = half widths from the bead's edge, none beyond 4.2. They count as bead (weld metal).

Seams that cross: the higher bead wins, and neither grooves nor halo are drawn on a bead.
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise as fractal_noise
from patina.tex.reference.value_noise import bspline_weights, fade_quintic, value_at

F32 = np.float32
U32 = np.uint32
PLATE = 0.25
ALIGNS = ("center", "edge")
ALIGN_ORIGIN = {"center": 0.5, "edge": 0.0}
SLOW = 0.16             # tile widths per cell of the slow noises (wander, width)


def reach(p):
    """How far from its line a seam can draw anything, in texels."""
    hw = F32(0.5) * F32(p["width"])
    far = (hw * (F32(1.0) + F32(0.75) * F32(p["width_var"]) + F32(0.6) * F32(p["rough"])) + F32(1.3) * F32(p["wander"])
           + max(F32(0.22) * hw + F32(1.0), F32(1.5) * F32(p["halo_width"])) + F32(2.0))
    return max(far, F32(5.5) * hw + F32(2.0)) if p["spatter"] > 0 else far


def _lines(p):
    nx, ny = (int(v) for v in p["panels"])
    if nx or ny:
        o = ALIGN_ORIGIN[p["align"]]
        return ([((i + o) / nx, 0.0, 0.0, 1.0) for i in range(nx)]
                + [(0.0, (j + o) / ny, 1.0, 0.0) for j in range(ny)])
    (ax, ay), (bx, by) = p["start"], p["end"]
    return [(float(ax), float(ay), float(bx) - float(ax), float(by) - float(ay))]


def seam_table(ctx, p) -> np.ndarray:
    w = float(ctx.size[0])
    r = float(reach(p)) / w
    rows = []
    for k, (ax, ay, dx, dy) in enumerate(_lines(p)):
        length = math.hypot(dx, dy)
        gx, gy = round(dx), round(dy)
        endless = length > 0.5 and abs(dx - gx) < 1e-6 and abs(dy - gy) < 1e-6
        if endless:
            g = math.gcd(gx, gy)
            dx, dy = gx / g, gy / g
            length = math.hypot(dx, dy)
        elif length < 1e-3:                      # start = end: a tack weld
            dx, dy, length = 1e-3, 0.0, 1e-3
        ux, uy = dx / length, dy / length
        n = max(1, round(length * w / float(p["ripple_spacing"])))
        span = 5
        seen = set()
        for my, mx in sorted(((my, mx) for my in range(-span, span + 1) for mx in range(-span, span + 1)),
                             key=lambda m: (abs(m[0]) + abs(m[1]), m)):
            sx, sy = ax + mx, ay + my
            if endless:
                # copies on the same line are the same seam; keep the lines that pass near the tile
                off = sy * ux - sx * uy
                corners = [y * ux - x * uy for x in (0.0, 1.0) for y in (0.0, 1.0)]
                if round(off, 7) in seen or off < min(corners) - r or off > max(corners) + r:
                    continue
                seen.add(round(off, 7))
            elif (max(sx, sx + dx) < -r or min(sx, sx + dx) > 1.0 + r
                  or max(sy, sy + dy) < -r or min(sy, sy + dy) > 1.0 + r):
                continue
            rows += [(sx, sy, ux, uy), (length, float(n), float(endless), float(k))]
    cells = min(max(round(1.6 * w / max(float(p["halo_width"]), 1e-3)), 4), 256)
    width = max(float(p["width"]), 1e-3)
    own = min(max(round(w / width), 4), 256), min(max(round(w / (0.3 * width)), 4), 4096)
    return np.array([(len(rows) / 2, cells, *own), *rows], dtype=F32)


def _smooth(x):
    x = np.clip(x, F32(0.0), F32(1.0))
    return (x * x * (F32(3.0) - F32(2.0) * x)).astype(F32)


def _slow(key, k, x, n):
    """Smooth (cubic B-spline) 1D noise, about -0.7..0.7, at x (cells), period n, stream k."""
    i = np.floor(x)
    w = bspline_weights((x - i).astype(F32))
    i = i.astype(np.int64)
    acc = np.zeros(x.shape, F32)
    for j in range(4):
        acc = (acc + w[j] * rng.u01(rng.hash2(key, U32(k), np.mod(i + j - 1, n).astype(U32)))).astype(F32)
    return (F32(2.0) * acc - F32(1.0)).astype(F32)


def _value(key, k, x, n):
    """1D value noise in [0, 1) at x (cells), period n, stream k (an array or a number)."""
    i = np.floor(x)
    t = fade_quintic((x - i).astype(F32))
    i = i.astype(np.int64)
    a = rng.u01(rng.hash2(key, k, np.mod(i, n).astype(U32)))
    b = rng.u01(rng.hash2(key, k, np.mod(i + 1, n).astype(U32)))
    return (a + (b - a) * t).astype(F32)


def _ripple(key, q, n, endless, tail, jit):
    """(position 0..1 between the creases around q, ripple number). The last puddle of a seam with ends
    runs on for ``tail`` ripples."""
    def crease(k):
        return (k.astype(F32) + jit * (rng.u01(rng.hash2(key, U32(31), np.mod(k, n).astype(U32))) - F32(0.5))
                ).astype(F32)

    k0 = np.floor(q).astype(np.int64)
    e0, e1 = crease(k0), crease(k0 + 1)
    k = np.where(q >= e1, k0 + 1, np.where(q >= e0, k0, k0 - 1))
    if not endless:
        k = np.minimum(k, n)
    lo = crease(k)
    span = (crease(k + 1) - lo).astype(F32)
    if not endless:
        span = np.where(k == n, tail, span).astype(F32)
    return np.clip((q - lo) / span, F32(0.0), F32(1.0)).astype(F32), k


def _arch(t):
    """0 at both creases, 1 at the top, which lies nearer to the crease behind."""
    u = (F32(1.8) * t / (F32(1.0) + F32(0.8) * t)).astype(F32)
    return (F32(4.0) * u * (F32(1.0) - u)).astype(F32)


def _restart(key, x, n, endless, scale, bow):
    """Where the welder stopped and went on: (the crater left at the stop, the lump of the new start)."""
    i0 = np.floor(x).astype(np.int64)
    dip, lump = np.zeros(x.shape, F32), np.zeros(x.shape, F32)
    for i in (i0 - 1, i0, i0 + 1):
        w = np.mod(i, n).astype(U32)
        on = rng.u01(rng.hash2(key, U32(42), w)) < F32(0.75)
        if not endless:
            on &= (i >= 0) & (i < n)
        ds = ((x - i.astype(F32) - F32(0.2) - F32(0.6) * rng.u01(rng.hash2(key, U32(41), w))) * scale + bow).astype(F32)
        a, b = ((ds + F32(1.0)) / F32(0.7)).astype(F32), ((ds - F32(0.7)) / F32(0.9)).astype(F32)
        size = (F32(0.4) + F32(0.6) * rng.u01(rng.hash2(key, U32(43), w))).astype(F32)
        dip = np.where(on, np.maximum(dip, np.exp(-a * a) * size), dip).astype(F32)
        lump = np.where(on, np.maximum(lump, np.exp(-b * b) * size), lump).astype(F32)
    return dip, lump


def weld_seam(ctx, inputs, p):
    w, h = ctx.size
    W = F32(w)
    one, half, zero = F32(1.0), F32(0.5), F32(0.0)
    s0 = rng.hash_seed(ctx.seed, p["seed"])
    tab = seam_table(ctx, p)
    U, V = np.meshgrid(((np.arange(w, dtype=F32) + half) / F32(w)).astype(F32),
                       ((np.arange(h, dtype=F32) + half) / F32(h)).astype(F32))
    wv, rd = F32(p["width_var"]), F32(p["ripple_depth"])
    hw0 = F32(half * F32(p["width"]))
    far = reach(p)
    tw = F32(0.22) * hw0
    tw1 = max(tw, one)

    # the ragged edge of the halo: one field for all seams
    rag, amp, total = np.zeros((h, w), F32), one, zero
    for o in range(3):
        f = int(tab[0, 1]) << o
        wo = F32(np.clip(F32(1.5) - F32(f) / W, zero, one))
        if wo > 0:
            v = value_at(rng.hash_seed(s0, 70 + o), (U * F32(f)).astype(F32), (V * F32(f)).astype(F32), f, f, "quintic")
            rag = (rag + amp * wo * (v - half)).astype(F32)
        total, amp = F32(total + amp), F32(amp * F32(0.7))
    rag = (rag / total).astype(F32)
    kw = F32(F32(2.0) * F32(p["rough"]))
    kc = min(kw, one)
    jit = F32(F32(0.3) + F32(0.3) * kc)
    nz = [None] * 4
    if kw > 0:
        rag = (rag + F32(0.8) * kc * fractal_noise(rng.hash_seed(s0, 75), U, V, 4 * int(tab[0, 1]), W, 7, 0.7)).astype(F32)
        bn = int(tab[0, 2])
        nz = [fractal_noise(rng.hash_seed(s0, 80 + i), U, V, f * bn, W, o, g)                # edge, crown, ripples, scale
              for i, (f, o, g) in enumerate(((1, 8, 0.55), (1, 7, 0.45), (2, 6, 0.42), (5, 7, 0.75)))]

    top, bead, toe = (np.zeros((h, w), F32) for _ in range(3))
    e_halo = np.full((h, w), F32(1e9), F32)              # texels to the nearest bead's edge
    for m in range(int(tab[0, 0])):
        ax, ay, ux, uy = tab[1 + 2 * m]
        length, nf, endless, num = tab[2 + 2 * m]
        rx, ry = (U - ax).astype(F32), (V - ay).astype(F32)
        s = (rx * ux + ry * uy).astype(F32)
        c = ((ry * ux - rx * uy) * W).astype(F32)
        near = np.abs(c) <= far
        if not endless:
            near &= (s * W >= -far) & ((s - length) * W <= far)
        if not near.any():
            continue
        s, c = s[near], c[near]
        key = rng.hash_seed(s0, U32(num))
        n1, n2, n3, n4 = (v[near] if v is not None else None for v in nz)
        if float(p["spatter"]) > 0:
            sn = F32(tab[0, 3])
            px, py = (U[near] * sn).astype(F32), (V[near] * sn).astype(F32)
            drop, mask = np.zeros(s.shape, F32), np.zeros(s.shape, F32)
            for gy in (-1, 0, 1):
                for gx in (-1, 0, 1):
                    qx, qy = (np.floor(px) + F32(gx)).astype(F32), (np.floor(py) + F32(gy)).astype(F32)
                    hh = rng.hash2(rng.hash_seed(s0, 84), np.mod(qx.astype(np.int64), int(sn)).astype(U32),
                                   np.mod(qy.astype(np.int64), int(sn)).astype(U32))
                    ox = ((qx + rng.u01(rng.hash2(hh, U32(1), U32(0))) - px) / sn).astype(F32)
                    oy = ((qy + rng.u01(rng.hash2(hh, U32(2), U32(0))) - py) / sn).astype(F32)
                    cb = (c + (oy * ux - ox * uy) * W).astype(F32)
                    away = np.abs(cb)
                    if not endless:
                        sb = (s + ox * ux + oy * uy).astype(F32)
                        over = (np.maximum(np.maximum(-sb, sb - length), zero) * W).astype(F32)
                        away = np.sqrt(cb * cb + over * over).astype(F32)
                    t = (away / hw0 - one).astype(F32)
                    on = ((t >= F32(0.35)) & (t <= F32(4.2))
                          & (rng.u01(rng.hash2(hh, U32(0), U32(0))) < F32(0.7) * F32(p["spatter"]) * np.exp(F32(-0.8) * t)))
                    u = rng.u01(rng.hash2(hh, U32(3), U32(0)))
                    rad = (hw0 * (F32(0.04) + F32(0.16) * u * u * u)).astype(F32)
                    wide = np.maximum(rad, F32(0.75)).astype(F32)
                    dist = (np.sqrt(ox * ox + oy * oy) * W * (one + F32(1.2) * (n1 if n1 is not None else zero))).astype(F32)
                    share = ((rad / wide) * (rad / wide)).astype(F32)
                    ball = np.sqrt(np.maximum(one - (dist / wide) * (dist / wide), zero)) * np.minimum(F32(0.9) * rad / hw0, one) * share
                    drop = np.where(on, np.maximum(drop, ball), drop).astype(F32)
                    mask = np.where(on, np.maximum(mask, np.clip(wide - dist + half, zero, one) * share), mask).astype(F32)
            top[near], bead[near] = np.maximum(top[near], drop), np.maximum(bead[near], mask)
        n = int(nf)
        cells = int(max(F32(np.floor(length / F32(SLOW) + half)), F32(2.0)))
        x1 = (s / length * F32(cells)).astype(F32)
        p1 = (s / length * nf).astype(F32)
        spacing = F32(length * W / nf)                                   # texels per ripple
        c = (c - F32(p["wander"]) * (_slow(key, 1, x1, cells) + F32(0.3) * _slow(key, 2, x1 * F32(2.0), 2 * cells))).astype(F32)
        # the puddle's half width, pinched at the creases
        te, _ = _ripple(key, p1, n, bool(endless), one, jit)
        hw = (hw0 * (one + wv * (F32(0.6) * _slow(key, 3, x1 * F32(2.0), 2 * cells)
                                 + F32(0.3) * (_value(key, U32(4), p1, n) - half)))).astype(F32)
        fade = F32(np.clip(spacing / F32(2.5) - F32(0.6), zero, one))    # ripples under 4 texels fade out
        hw = (hw * (one - F32(0.09) * rd * fade * (one - _arch(te)))).astype(F32)
        dip = lump = zero
        if kw > 0:
            rn = max(int(np.floor(length * W / (F32(18.0) * hw0) + half)), 1)
            xs = np.minimum(c * c / (hw * hw), one).astype(F32)
            dip, lump = _restart(key, (s / length * F32(rn)).astype(F32), rn, bool(endless), F32(length * W / F32(rn) / hw0),
                                 (F32(0.6) * (one - xs)).astype(F32))
            dip, lump = (dip * kc).astype(F32), (lump * kc).astype(F32)
            hw = (hw * (one + F32(0.32) * kw * n1 + F32(0.1) * lump)).astype(F32)
        side = np.where(c < zero, U32(1), U32(0)).astype(U32)
        d = np.abs(c)
        if not endless:
            over = (np.maximum(np.maximum(-s, s - length), zero) * W).astype(F32)
            d = np.sqrt(c * c + over * over).astype(F32)
        x = np.minimum(d / hw, one).astype(F32)
        x2 = (x * x).astype(F32)
        bow = (F32(0.9) * hw / spacing).astype(F32)
        bent = zero
        if kw > 0:                                                       # arcs lean, open and close, and are crooked
            bow = (bow * (one + F32(0.45) * kw * _slow(key, 7, x1 * F32(5.0), 5 * cells))).astype(F32)
            bent = (kw * (F32(0.3) * bow * _slow(key, 8, x1 * F32(4.0), 4 * cells) * np.clip(c / hw, -one, one)
                          + F32(0.15) * hw / spacing * n3)).astype(F32)
        t, k = _ripple(key, (p1 + bow * (one - x2) + bent).astype(F32), n, bool(endless), F32(2.0) * bow + one, jit)
        arch = _arch(t)
        flat = (arch + (one - (one - arch) ** 3 - arch) * F32(0.6) * kc).astype(F32)       # broad puddles, narrow creases
        up = (flat * (F32(0.75) + F32(0.25) * rng.u01(rng.hash2(key, U32(32), np.mod(k, n).astype(U32))))).astype(F32)
        up = (F32(0.6) + (up - F32(0.6)) * fade).astype(F32)
        crown = (one - half * x2 - half * x2 * x2).astype(F32)
        deep = rd
        if kw > 0:
            u = rng.u01(rng.hash2(key, U32(33), np.mod(k, n).astype(U32)))
            deep = np.clip(rd * (one + kc * (F32(1.1) * u * u - F32(0.65)))
                           * (one + F32(0.6) * kw * _slow(key, 9, x1 * F32(5.0), 5 * cells)), zero, one).astype(F32)
            crown = (crown * np.clip(one - F32(0.10) * kw + F32(0.55) * kw * n2 + F32(0.12) * kw * n4 + F32(0.25) * lump - half * dip,
                                     zero, one)).astype(F32)
        e = (d - hw).astype(F32)                                         # texels outside the bead's edge
        b = np.clip(half - e, zero, one).astype(F32)
        groove = np.where(e >= zero, one - _smooth(e / tw1), one - _smooth(-e / (F32(0.45) * tw1))).astype(F32)
        groove = (groove * (tw / tw1) * (F32(0.5) + half * _value(key, U32(5) + side, x1 * F32(6.0), 6 * cells))).astype(F32)
        if kw > 0:
            groove = (groove * np.clip(one - F32(0.15) * kw + F32(1.4) * kw * n2, zero, one)).astype(F32)
        top[near] = np.maximum(top[near], crown * (one - F32(0.6) * deep * (one - up)))
        bead[near] = np.maximum(bead[near], b)
        toe[near] = np.maximum(toe[near], groove)
        e_halo[near] = np.minimum(e_halo[near], np.maximum(e, zero))
    halo = np.zeros((h, w), F32)
    if float(p["halo_width"]) > 0:
        e2 = (e_halo / F32(p["halo_width"])).astype(F32)
        halo = (_smooth((F32(1.15) * (one - e2) + F32(1.7) * rag - F32(0.25)) * F32(2.0))
                * (one - _smooth((e2 - one) * F32(2.0))) * (one - F32(0.4) * np.minimum(e2, one))).astype(F32)
    toe = (toe * (one - top)).astype(F32)
    plate = F32(PLATE)
    return {"height": (plate + (one - plate) * top - plate * F32(p["undercut"]) * toe).astype(F32),
            "bead": bead, "toe": toe, "halo": (halo * (one - bead)).astype(F32)}
