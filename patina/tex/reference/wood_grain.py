"""numpy reference for wood_grain (patina/tex/wgsl/noise/wood_grain.wgsl): timber as a cut through a log.

A board is a plane through the growth rings of a trunk. Growth rings are cylinders around the pith,
so on the board a point is on ring R = sqrt(X^2 + D^2): X is how far it lies across the board from the
line over the pith, D how deep the cut runs beside the pith there. Far from that line the rings are
straight, close lines; over it, where D changes slowly along the board, they turn into long arches (the
cathedral figure). No noise goes through a periodic function: the only thing that bends a ring is D,
the slow wander of the grain and the knots, so there are no contour-map blobs.

Coordinates: a = position along the grain, c = across it, both tile fractions. Everything random is
hashed from (seed, id), so each board has its own rings, fibres, knots and checks; the pattern itself
is periodic over the tile (whole lattices of cells), so a board that runs over the tile border goes on.

- direction "auto": along the longer side of the board, from how fast uv changes between texels (a
  board's uv runs 0..1 over its length and its width); without uv along x.
- X = uv across - 0.5 - (the board's pith line) in board widths. inv = board widths per tile width,
  also from uv, turns sideways moves in tile widths into board widths.
- Without uv the tile is one sheet of straight-grained wood: phase = N (c + a slow wander), N a whole
  number of years (it wraps), the wander too gentle to turn a ring back, so there are no closed rings.
- D = d0 + ring_warp (amp ramp(a) + 0.1 vn(a)); ramp climbs over 80 % of the tile and falls back over
  20 %, so arches point one way along most of a board and an endless board closes one long eye per tile.
- phase = rings x f x R + 0.9 vn(0.35 phase) + 1.6 vn(0.11 phase): lean and fat years, single ones and
  runs of them (the sum still only rises), plus 0.6 fiber_strength x the coarse fibres, so a ring frays
  out along the fibres instead of being drawn with a pen; t = fract(phase). Every year has its own
  strength (0.3 to 1). late = wide early wood
  climbs into a thin band of late wood that stops sharply at the end of the year. Over the pith line
  (|X| small against R), where the cut runs along a ring, the bands are wide and fainter.
- Knots: a jittered 5 x 5 lattice, one knot per cell with chance ``knots``. The grain passes a knot as a
  stream passes a post: a line at dc beside it comes from dc (1 - R^2 / r^2), r the distance in the
  knot's own (longer along the grain) metric, faded out at r = KNOT_REACH.
- The knot's rim and heart are made ragged by a noise down to the texel (burr).
- Fibres: up to six octaves of streaks (fiber_scale cells across, each next one twice as fine), until two of
  their cells fit in a texel. The coarse ones are 24 times longer than wide, the finest 8 times (ASPECT): if all
  were equally drawn out, nothing would happen along the grain and the wood would look like a stretched picture. The fine
  ones carry the most contrast: that is what makes it wood close up and not brush strokes. From the third
  octave on they are gradient noise (_fine), whose mean over a few cells is 0. Pores: thin lenses along
  the grain, mostly in the early wood.
  Fibres and rings are fine across the grain and slow along it, so each texel averages four samples
  across it; an octave or a ring too fine even for those fades to its mean.
- Splinters: broken fibres in four sizes (_strands, STRANDS), 6 to 9 times longer than wide. Each ends in a ragged
  point where it broke, stands up there or is torn out, and sinks into the wood towards its other end.
- Checks: two lattices of splits, few large ones (24 x 4) and many hairlines (89 x 13). A split keeps to one
  fibre and hops to the next (_steps), widens and closes on its way, and tapers to both ends.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise as fractal_noise
from patina.tex.reference.value_noise import fade_quintic

F32 = np.float32
U32 = np.uint32
DIRECTIONS = ("auto", "x", "y")
TAU = F32(6.2831853)
KNOT_CELLS = 5
KNOT_REACH = F32(0.105)      # tile widths; x the longest knot (1.8) stays under one lattice cell
ASPECT = (24, 20, 15, 11, 9, 8)      # length for width, per octave
STRANDS = ((1, 2, 9, 0.55), (1, 1, 8, 0.5), (2, 1, 7, 0.45), (4, 1, 6, 0.4))      # cells across = fiber_scale * a // b, length for width, strength
OCTAVES = 6                    # of fibres, as far as the texels allow
CHECKS = ((16, 24, 4, 0.55, 1.0), (19, 89, 13, 0.4, 0.45))      # key, cells across, along, share at checks=1, width
TAPS = 4                       # samples across the grain per texel
LATE_MEAN = F32(0.27)          # mean of the late wood profile over a year


def _u(key, x, y=0):
    return rng.u01(rng.hash2(key, x, y))


def _wrap(i, n):
    return np.mod(i, n).astype(U32)


def smooth(x):
    x = np.clip(x, F32(0.0), F32(1.0))
    return (x * x * (F32(3.0) - F32(2.0) * x)).astype(F32)


def _vn1(key, k, x, n):
    """1D value noise in [0, 1) at x (cells), period n cells, stream k."""
    i = np.floor(x)
    t = fade_quintic((x - i).astype(F32))
    i = i.astype(np.int64)
    a, b = _u(key, U32(k), _wrap(i, n)), _u(key, U32(k), _wrap(i + 1, n))
    return (a + (b - a) * t).astype(F32)


def _streaks(key, c, a, nc, na):
    """Value noise of nc cells across (each column with its own shift along) and na along."""
    ic = np.floor(c)
    tc = fade_quintic((c - ic).astype(F32))
    ic = ic.astype(np.int64)

    def column(i):
        i = _wrap(i, nc)
        x = (a + rng.u01(rng.hash3(key, i, 0, 7))).astype(F32)
        j = np.floor(x)
        t = fade_quintic((x - j).astype(F32))
        j = j.astype(np.int64)
        v0, v1 = rng.u01(rng.hash3(key, i, _wrap(j, na), 1)), rng.u01(rng.hash3(key, i, _wrap(j + 1, na), 1))
        return (v0 + (v1 - v0) * t).astype(F32)

    v0, v1 = column(ic), column(ic + 1)
    return (v0 + (v1 - v0) * tc).astype(F32)


def _fine(key, c, a, nc, na):
    """Streaks whose mean over a few cells is 0 (gradient noise across, values wandering along): the finest fibres, which a
    texel averages, then fade out evenly instead of leaving a stain. About -0.5..0.5."""
    i = np.floor(c)
    t = (c - i).astype(F32)
    i = i.astype(np.int64)

    def column(i):
        i = _wrap(i, nc)
        x = (a + rng.u01(rng.hash3(key, i, 0, 7))).astype(F32)
        j = np.floor(x)
        f = fade_quintic((x - j).astype(F32))
        j = j.astype(np.int64)
        v0, v1 = rng.u01(rng.hash3(key, i, _wrap(j, na), 1)), rng.u01(rng.hash3(key, i, _wrap(j + 1, na), 1))
        return (v0 + (v1 - v0) * f - F32(0.5)).astype(F32)

    f, one = fade_quintic(t), F32(1.0)
    return (F32(3.0) * (column(i) * t * (one - f) + column(i + 1) * (t - one) * f)).astype(F32)


def _steps(key, k, x):
    """Noise that stays on one level and then jumps: a split keeps to its fibre and hops over to the next."""
    i = np.floor(x)
    n = i.astype(np.int64)
    u, v = _u(key, U32(k), (n & 255).astype(U32)), _u(key, U32(k), ((n + 1) & 255).astype(U32))
    return (u + (v - u) * smooth(((x - i).astype(F32) - F32(0.35)) / F32(0.3))).astype(F32)


def cover(half, d):
    """Share of a texel at distance d (texels) from the middle of a line 2 half wide."""
    h = F32(0.5)
    return np.clip(np.minimum(half, d + h) - np.maximum(-half, d - h), F32(0.0), F32(1.0)).astype(F32)


def _step(a, axis):
    """How fast a changes per texel: the smaller of the two one-sided steps (the other one may cross
    into the next board)."""
    return np.minimum(np.abs(np.roll(a, -1, axis) - a), np.abs(a - np.roll(a, 1, axis))).astype(F32)


def _strands(key, c, a, nc, na, share, W, rag):
    """Broken fibres, -1..1: one per cell with chance share. It ends in a ragged point where it broke, standing up (or torn out), and sinks into the
    wood towards its other end. rag = a noise that frays the outline."""
    one, half = F32(1), F32(0.5)
    ic = np.floor(c)
    out = np.zeros(c.shape, F32)
    soft = F32(max(nc / W, 0.08))
    for di in (-1, 0, 1):
        i = _wrap((ic + F32(di)).astype(np.int64), nc)
        aa = (a + rng.u01(rng.hash3(key, i, 0, 7))).astype(F32)
        ja = np.floor(aa)
        for dj in (-1, 0, 1):
            j = ja + F32(dj)
            h = rng.hash2(key, i, _wrap(j.astype(np.int64), na))
            on = _u(h, 0) < share
            u1 = _u(h, 1)
            t = ((aa - j - half * _u(h, 2)) / (F32(0.25) + F32(0.75) * u1 * u1)).astype(F32)
            t = np.where(_u(h, 3) < half, t, one - t).astype(F32) + F32(0.10) * rag
            s = np.clip(t, 0, 1).astype(F32)
            wide = (F32(0.2) + F32(0.4) * _u(h, 5)) * np.sqrt(np.clip(t / F32(0.16), 0, 1)) * (one - F32(0.6) * s)
            d = np.abs(c - (ic + F32(di)) - half - F32(0.35) * (_u(h, 6) - half) - F32(0.5) * (_u(h, 4) - half) * s * s - F32(0.30) * rag)
            m = np.clip((wide - d) / soft + half, 0, 1) * np.clip(wide / soft * F32(2), 0, 1) * np.clip((one - t) / F32(0.4), 0, 1) * (t > 0)
            v = m * np.where(_u(h, 7) < F32(0.5), one, -one) * (F32(0.35) + F32(0.65) * _u(h, 8)) * (one - F32(0.5) * s)
            out = np.where(on & (np.abs(v) > np.abs(out)), v, out).astype(F32)
    return out


def _splinters(p, key, c, a, push, W):
    """Broken fibres of all sizes together, about -1..1: added to the fibres."""
    fs = int(p["fiber_scale"])
    kf = rng.hash_seed(key, 13)
    c = (c + push).astype(F32)
    rag = _fine(rng.hash_seed(kf, 31), (c * F32(fs * 4)).astype(F32), (a * F32(fs)).astype(F32), fs * 4, fs)
    out = np.zeros(c.shape, F32)
    for q, (num, den, asp, am) in enumerate(STRANDS):
        nc = fs * num // den
        na = max(nc // asp, 2)
        wo = F32(np.clip(F32(2.0) - F32(nc) / (F32(0.5) * W), 0, 1))
        if wo <= 0:
            break
        out = (out + F32(am) * wo * _strands(rng.hash_seed(kf, 32 + q), (c * F32(nc)).astype(F32), (a * F32(na)).astype(F32), nc, na, F32(0.6), W, rag)).astype(F32)
    return (F32(p["splinters"]) * out).astype(F32)


def _grain(p, key, c, a, push, dens, across, inv, W, broken):
    """The grain at one point per texel: fibres, pores and growth rings. push = shift of the grain line,
    dens = years per board width, across = board widths from the board's middle (None without uv), broken = the splinters."""
    one, half, zero = F32(1.0), F32(0.5), F32(0.0)
    warp = F32(p["ring_warp"])
    # ---- fibres and pores
    fs = int(p["fiber_scale"])
    kf = rng.hash_seed(key, 13)
    fib = np.zeros(c.shape, F32)
    fray = fib                                               # the coarse fibres alone
    amp = F32(0.45)
    for o in range(OCTAVES):
        nc = fs << o
        na = max(nc // ASPECT[o], 2)
        wo = F32(np.clip(F32(2.0) - F32(nc) / (F32(2.0) * W), zero, one))
        if wo <= 0:
            break
        x, y = (c * F32(nc) + push * F32(nc)).astype(F32), (a * F32(na)).astype(F32)
        v = _streaks(rng.hash_seed(kf, o), x, y, nc, na) - half if o < 2 else _fine(rng.hash_seed(kf, o), x, y, nc, na)
        fib = (fib + amp * wo * v).astype(F32)
        if o == 1:
            fray = fib
        amp = min(F32(amp + F32(0.3)), F32(1.05))                       # the fine ones carry the most contrast
    fib = (fib + broken).astype(F32)
    kp = rng.hash_seed(key, 14)
    nc, na = 2 * fs, max(fs // 5, 2)
    pc, pa = (c * F32(nc) + push * F32(nc)).astype(F32), (a * F32(na)).astype(F32)
    ic, ia = np.floor(pc), np.floor(pa)
    tex = F32(W / F32(nc))                                   # texels per cell across
    pore = np.zeros(c.shape, F32)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            i, j = ic + F32(di), ia + F32(dj)
            ck = rng.hash2(kp, _wrap(i.astype(np.int64), nc), _wrap(j.astype(np.int64), na))
            on = _u(ck, 0) < F32(0.5)
            dc = np.abs((pc - i) - _u(ck, 1)).astype(F32)
            da = ((pa - j) - _u(ck, 2)).astype(F32)
            tl = (da / (F32(0.35) + F32(0.6) * _u(ck, 3))).astype(F32)
            wd = ((F32(0.1) + F32(0.16) * _u(ck, 4)) * tex).astype(F32)
            wide = np.maximum(wd, F32(0.3)).astype(F32)
            v = (np.clip(one - tl * tl, zero, one) * np.clip(one - dc * tex / wide, zero, one)
                 * (wd / wide)).astype(F32)
            pore = np.where(on, np.maximum(pore, v), pore).astype(F32)

    # ---- growth rings
    r = [_u(key, U32(k), 1) for k in range(5)]           # the board's own numbers
    if across is not None:
        x = (across + push * inv - F32(1.5) * (r[0] - half)).astype(F32)
        q = (a + r[1]).astype(F32)
        q = (q - np.floor(q)).astype(F32)
        q = np.where(r[2] < half, q, one - q).astype(F32)
        ramp = np.where(q < F32(0.8), smooth(q / F32(0.8)), one - smooth((q - F32(0.8)) / F32(0.2))).astype(F32)
        d = (F32(0.05) + F32(0.3) * r[3] + warp * ((F32(0.3) + F32(0.9) * r[4]) * ramp
             + F32(0.2) * _vn1(key, 21, a * F32(5.0), 5) + F32(0.1) * _vn1(key, 23, a * F32(13.0), 13)
             + F32(0.05) * _vn1(key, 24, a * F32(31.0), 31))).astype(F32)
        rad = np.sqrt(x * x + d * d).astype(F32)
        side = (np.abs(x) / rad).astype(F32)
        ph = (rad * dens).astype(F32)
        ph = (ph + F32(0.9) * _vn1(key, 22, ph * F32(0.35), 1024) + F32(1.6) * _vn1(key, 25, ph * F32(0.11), 1024)).astype(F32)   # lean and fat years
        foot = (dens * inv * side / W).astype(F32)                          # years per texel
    else:
        side = one
        years = np.maximum(np.floor(dens * F32(4.0) + half), one).astype(F32)
        bend = _streaks(rng.hash_seed(key, 17), c * F32(3.0), a * F32(2.0), 3, 2)
        ph = (c * years + push * years + F32(0.12) * warp * years * bend).astype(F32)
        foot = (years / W).astype(F32)
    ph = (ph + F32(0.6) * F32(p["fiber_strength"]) * fray + F32(2.0)).astype(F32)          # rings feather out along the fibres
    n = np.floor(ph)
    t = (ph - n).astype(F32)
    fall = np.clip(half * foot, F32(0.1), F32(0.6)).astype(F32)
    if across is None:
        n = np.mod(n, years)
    year = (F32(0.3) + F32(0.7) * _u(rng.hash_seed(key, 15), n.astype(np.int64).astype(U32))).astype(F32)
    late = (smooth((t - F32(0.25)) / F32(0.7)) * (one - smooth((t - one + fall) / fall)) * year).astype(F32)
    show = (np.clip(F32(2.0) - foot, zero, one) * (F32(0.5) + half * smooth(side * F32(1.2)))).astype(F32)
    late = (LATE_MEAN + (late - LATE_MEAN) * show).astype(F32)

    y = (F32(3.0) * F32(p["ring_strength"]) * (late - LATE_MEAN)
         + F32(p["fiber_strength"]) * (F32(2.2) * fib
         - F32(3.0) * (pore * (F32(0.25) + F32(1.25) * (one - smooth((t - F32(0.2)) / F32(0.4)))) - F32(0.06)))      # pores: mostly in the early wood
         ).astype(F32)
    return (half + half * y / np.sqrt(one + y * y)).astype(F32)


def wood_grain(ctx, inputs, p):
    w, h = ctx.size
    W = F32(w)
    one, half, zero = F32(1.0), F32(0.5), F32(0.0)
    s = rng.hash_seed(ctx.seed, p["seed"])
    uv, idv = inputs.get("uv"), inputs.get("id")
    U, V = np.meshgrid(((np.arange(w, dtype=F32) + half) / F32(w)).astype(F32),
                       ((np.arange(h, dtype=F32) + half) / F32(h)).astype(F32))
    key = rng.hash_seed(s, idv if idv is not None else np.zeros((h, w), U32))

    # ---- which way the grain runs, and how wide the board is
    up = np.full((h, w), p["direction"] == "y")
    inv = np.full((h, w), one)
    if uv is not None:
        gx, gy = _step(uv[..., 0], 1), _step(uv[..., 1], 0)
        if p["direction"] == "auto":
            up = gy < F32(0.98) * gx
        inv = np.clip(np.where(up, gx, gy) * W, one, W).astype(F32)
    c = np.where(up, U, V).astype(F32)
    a = np.where(up, V, U).astype(F32)

    # ---- knots
    kk = rng.hash_seed(key, 11)
    kc, ka = np.floor(c * F32(KNOT_CELLS)), np.floor(a * F32(KNOT_CELLS))
    push = np.zeros((h, w), F32)
    knot = np.zeros((h, w), F32)
    rim = np.zeros((h, w), F32)
    heart = np.full((h, w), half)
    split = np.zeros((h, w), F32)
    cell = F32(1.0 / KNOT_CELLS)
    burr = np.zeros((h, w), F32)                                  # ragged bark, rough heart
    if float(p["knots"]) > 0:
        for b in np.unique(kk):                                      # one field per board
            on = kk == b
            burr[on] = fractal_noise(rng.hash_seed(b, 1), U[on], V[on], 48, W, 7, 0.62)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            i, j = kc + F32(di), ka + F32(dj)
            ck = rng.hash2(kk, _wrap(i.astype(np.int64), KNOT_CELLS), _wrap(j.astype(np.int64), KNOT_CELLS))
            on = _u(ck, 0) < F32(p["knots"])
            if not on.any():
                continue
            dc = ((c * F32(KNOT_CELLS) - i - _u(ck, 1)) * cell).astype(F32)
            da = ((a * F32(KNOT_CELLS) - j - _u(ck, 2)) * cell / (F32(1.2) + F32(0.6) * _u(ck, 3))).astype(F32)
            u4 = _u(ck, 4)
            rk = (F32(p["knot_size"]) * (F32(0.5) + F32(0.7) * u4 * u4)).astype(F32)      # texels
            rr = np.maximum(dc * dc + da * da, F32(1e-12)).astype(F32)
            # an outline that is not quite an oval: second and third harmonics of the angle
            c2, s2 = ((dc * dc - da * da) / rr).astype(F32), (F32(2.0) * dc * da / rr).astype(F32)
            ln = np.sqrt(rr).astype(F32)
            cs = (dc / ln).astype(F32)
            c3 = (cs * (F32(4.0) * cs * cs - F32(3.0))).astype(F32)
            wob = (one + F32(0.16) * (_u(ck, 5) - half) * c2 + F32(0.16) * (_u(ck, 6) - half) * s2
                   + F32(0.14) * (_u(ck, 7) - half) * c3 + F32(0.34) * burr).astype(F32)
            rn = (ln * W / (rk * wob)).astype(F32)                  # 1 on the knot's edge
            fade = np.clip(one - rr / (KNOT_REACH * KNOT_REACH), zero, one).astype(F32)
            mv = (dc / np.maximum(rn * rn, one) * fade * fade).astype(F32)
            push = np.where(on, push - mv, push).astype(F32)
            soft = np.maximum(F32(0.1), F32(0.75) / rk).astype(F32)
            m = (one - smooth((rn - one + soft) / (F32(2.0) * soft))).astype(F32)
            take = on & (m > knot)
            ph = (rn * F32(3.5) + _u(ck, 8)).astype(F32)
            pf = (ph - np.floor(ph)).astype(F32)
            ring = (F32(4.0) * pf * (one - pf)).astype(F32)
            show = np.clip(rk / F32(7.0) - half, zero, one).astype(F32)
            heart = np.where(take, F32(0.42) + (F32(0.4) * (ring - F32(0.6667)) + F32(0.9) * burr) * show
                             - F32(0.14) * np.minimum(rn, one), heart).astype(F32)
            knot = np.where(take, m, knot).astype(F32)
            b = smooth(one - np.abs(rn - one) / np.maximum(F32(0.22), F32(1.5) / rk))
            rim = np.where(on, np.maximum(rim, b * np.minimum(rk / F32(2.0), one)), rim).astype(F32)
            # the drying crack through the heart of a knot
            an = _u(ck, 9) * TAU
            q = (np.abs(dc * np.cos(an).astype(F32) + da * np.sin(an).astype(F32) + F32(0.35) * burr * rk / W) * W).astype(F32)
            sw = (rk * F32(0.09) * np.clip(one - rn / F32(0.85), zero, one)).astype(F32)
            split = np.where(on, np.maximum(split, cover(sw, q)), split).astype(F32)

    # ---- the grain line each texel lies on, as a shift across (tile widths)
    push = (push + F32(0.024) * F32(p["ring_warp"]) * (_streaks(rng.hash_seed(key, 12), c * F32(6.0), a * F32(3.0), 6, 3) - half
                    + F32(0.3) * (_streaks(rng.hash_seed(key, 18), c * F32(17.0), a * F32(9.0), 17, 9) - half)
                    + F32(0.12) * (_streaks(rng.hash_seed(key, 26), c * F32(53.0), a * F32(41.0), 53, 41) - half))).astype(F32)

    # ---- fibres, pores and rings, averaged over TAPS samples across the texel
    dens = (F32(p["ring_scale"]) * (F32(0.75) + F32(0.6) * _u(key, U32(5), 1))).astype(F32)
    across = (np.where(up, uv[..., 0], uv[..., 1]).astype(F32) - half) if uv is not None else None
    broken = _splinters(p, key, c, a, push, W) if p["splinters"] > 0 else np.zeros((h, w), F32)
    g = np.zeros((h, w), F32)
    for tap in range(TAPS):
        dt = F32(((F32(tap) + half) / F32(TAPS) - half) / W)
        x = None if across is None else (across + dt * inv).astype(F32)
        g = (g + _grain(p, key, (c + dt).astype(F32), a, push, dens, x, inv, W, broken) / F32(TAPS)).astype(F32)

    # ---- drying checks: a few big splits, many hairlines
    chk = np.zeros((h, w), F32)
    for kc_, nc, na, share, size in CHECKS:
        kd = rng.hash_seed(key, kc_)
        cc = ((c + push) * F32(nc)).astype(F32)
        ca = (a * F32(na)).astype(F32)
        ic, ia = np.floor(cc), np.floor(ca)
        chance = F32(F32(share) * F32(p["checks"]))
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                i, j = ic + F32(di), ia + F32(dj)
                ck = rng.hash2(kd, _wrap(i.astype(np.int64), nc), _wrap(j.astype(np.int64), na))
                on = _u(ck, 0) < chance
                if not on.any():
                    continue
                da = ((ca - j) - _u(ck, 2)).astype(F32)
                u3 = _u(ck, 3)
                tl = (da / (F32(0.25) + F32(0.7) * u3 * u3)).astype(F32)
                x = (da + F32(2.0)).astype(F32)
                sway = (F32(0.10) * (_vn1(ck, 5, x * F32(2.5), 64) - half) + F32(0.07) * (_steps(ck, 6, x * F32(13.0)) - half)
                        + F32(0.03) * (_steps(ck, 8, x * F32(41.0)) - half)).astype(F32)
                dc = (np.abs((cc - i) - _u(ck, 1) - sway) * W / F32(nc)).astype(F32)
                wd = ((F32(0.0004) + F32(0.0014) * _u(ck, 4)) * F32(size) * W * np.clip(one - tl * tl, zero, one)
                      * (F32(0.25) + F32(0.9) * _vn1(ck, 7, x * F32(19.0), 128) + F32(0.6) * _vn1(ck, 9, x * F32(83.0), 512))).astype(F32)
                chk = np.where(on, np.maximum(chk, cover(wd, dc)), chk).astype(F32)
    chk = np.maximum(chk * (one - knot), split).astype(F32)

    # ---- together
    g = ((g + (heart - g) * knot) * (one - F32(0.7) * rim)).astype(F32)
    hgt = ((F32(0.45) + half * g + F32(0.05) * knot) * (one - chk)).astype(F32)
    return {"grain": (g * (one - F32(0.85) * chk)).astype(F32), "height": hgt, "checks": chk, "knots": knot}
