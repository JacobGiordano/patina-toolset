"""Stamps, bucket grid and numpy reference for the scatter kernel
(patina/tex/wgsl/pattern/scatter.wgsl) and the stamp prefilter (scatter_reduce.wgsl).

How it works:

- The host draws every stamp from the node's random stream (``rng`` mirror of
  rng.wgsl, so it is the same on every device): centre, size, angle, value.
- It bins them into a G x G grid of cells in texel space: a stamp goes into
  every cell its bounding circle touches (wrapped). The table holds, per cell,
  (start, count) into a list of stamp records (two vec4 each), in stamp order.
- Each texel visits only the stamps listed for its cell, measures the offset
  to the nearest periodic copy of the centre, and evaluates the shape.
  Cost per texel is the local stamp density, not N.

Sizes thinner than ``MIN_HALF`` texels are widened to ``MIN_HALF`` and their
value dimmed by the same factor, so thin lines keep their average darkness at
every resolution instead of flickering in and out between texel centres.

``outline`` chooses between the exact shapes (``stamp_value``) and natural ones (``natural_value``): the same shapes as
they are found, every stamp different. Placement, size, angle, value and id are the same for both.
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise, smooth

F32 = np.float32
U32 = np.uint32
STAMP_SHAPES = ("disc", "square", "line", "star", "leaf", "pebble", "chip", "footprint", "tuft")
WIDTH_SHAPES = ("line", "leaf", "tuft")     # shapes whose width comes from aspect
PROFILES = ("flat", "dome", "cone")
COMBINES = ("max", "add")
OUTLINES = ("auto", "clean", "natural")
EXACT_SHAPES = ("disc", "square", "star")   # outline="auto" leaves these as drawn
MIN_HALF = 1.0           # texels (= the 1-texel edge ramp, so a widened stamp is a scaled copy)
STAR_INNER = 0.38        # inner radius of the 5-point star (m = 3) over its outer radius
PI = F32(3.14159265)
TAU = F32(6.2831853)
CHIP_N = 7


def _lerp(a, b, t):
    return F32(a) + (F32(b) - F32(a)) * t


def make_stamps(ctx, seed, count, shape, *, half_len, half_wid, angle_deg, spread_deg,
                value_lo, value_hi, evenness=0.0):
    """Stamp arrays (float32): x, y (texels), cos, sin, hl, hw (texels), value.

    half_len / half_wid: functions (h_scale, h_len) -> texel arrays.
    """
    w, h = ctx.size
    s = rng.hash_seed(ctx.seed, seed)
    i = np.arange(count, dtype=np.uint32)

    def hk(k):
        return rng.u01(rng.hash2(s, i, np.uint32(k))).astype(F32)

    if evenness > 0.0:
        # stratified: stamps take random cells of a ceil(sqrt(count))^2 grid, one each,
        # jittered by (1 - evenness) of a cell
        g = int(math.ceil(math.sqrt(count)))
        cells = np.arange(g * g, dtype=np.uint32)
        order = np.argsort(rng.u01(rng.hash2(s, cells, np.uint32(6))), kind="stable")[:count]
        jit = F32(1.0) - F32(evenness)
        gx = (order % g).astype(F32)
        gy = (order // g).astype(F32)
        x = ((gx + F32(0.5) + (hk(0) - F32(0.5)) * jit) / F32(g) * F32(w)).astype(F32)
        y = ((gy + F32(0.5) + (hk(1) - F32(0.5)) * jit) / F32(g) * F32(h)).astype(F32)
    else:
        x = (hk(0) * F32(w)).astype(F32)
        y = (hk(1) * F32(h)).astype(F32)
    hs, ha, hv, hl_ = hk(2), hk(3), hk(4), hk(5)
    ang = ((F32(angle_deg) + (ha - F32(0.5)) * F32(spread_deg)) * F32(0.017453292)).astype(F32)
    c = np.cos(ang).astype(F32)
    sn = np.sin(ang).astype(F32)
    hl = np.asarray(half_len(hs, hl_), dtype=F32)
    hw = np.asarray(half_wid(hs, hl_, hl), dtype=F32)
    val = _lerp(value_lo, value_hi, hv).astype(F32)
    # thin-feature widening with matching dimming (resolution-stable average)
    hl_e = np.maximum(hl, F32(MIN_HALF)).astype(F32)
    hw_e = np.maximum(hw, F32(MIN_HALF)).astype(F32)
    if shape == "line":
        dim = (hw / hw_e) * (np.minimum(hl, hl_e) / hl_e)
    elif shape in ("leaf", "tuft"):
        dim = (hl / hl_e) * (hl / hl_e)
        hw_e = (hl_e * (hw / np.maximum(hl, F32(1e-30)))).astype(F32)
    else:
        dim = (hl / hl_e) * (hl / hl_e)
        hw_e = hl_e
    val = (val * dim).astype(F32)
    return {"x": x, "y": y, "c": c, "s": sn, "hl": hl_e, "hw": hw_e, "v": val}


def inner_radius(shape, hl, hw):
    if shape == "line":
        return hw
    if shape == "star":
        return (hl * F32(STAR_INNER)).astype(F32)
    if shape in ("leaf", "tuft"):
        return np.maximum(hw, F32(0.5)).astype(F32)
    if shape in INNER_FACTOR:
        return (hl * F32(INNER_FACTOR[shape])).astype(F32)
    return hl


INNER_FACTOR = {"pebble": 0.6, "chip": 0.35, "footprint": 0.27}
REACH = {"square": 1.4143, "leaf": 1.31, "pebble": 1.19, "chip": 1.0, "footprint": 1.0, "tuft": 1.1}


def edge_width(shape, softness, st):
    return np.maximum(F32(softness) * inner_radius(shape, st["hl"], st["hw"]), F32(1.0)).astype(F32)


def natural_strength(p) -> float:
    """0 = the exact shapes; else how far a stamp departs from them (1 at rough = 0.5)."""
    on = p["outline"] == "natural" or (p["outline"] == "auto" and p["shape"] not in EXACT_SHAPES)
    return 2.0 * float(p["rough"]) if on else 0.0


# (a, b): a stamp of strength k ends within a + b k half lengths of its centre (measured, tests/test_scatter_shapes.py)
NATURAL_REACH = {"disc": (1.08, 0.24), "square": (1.43, 0.08), "line": (1.02, 0.03), "star": (1.01, 0.07), "leaf": (1.42, 0.14),
                 "pebble": (1.29, 0.14), "chip": (1.27, 0.17), "footprint": (1.01, 0.08), "tuft": (1.10, 0.43)}


def natural_reach(shape, k) -> float:
    """How far a natural stamp of strength k reaches from its centre, in half lengths."""
    a, b = NATURAL_REACH[shape]
    return a + b * k


def extent(shape, st, fw):
    """Bounding radius in texels (shape reach + half the edge ramp + 1 texel). shape "stamp":
    a bound stamp image covers the square [-hl, hl]^2, so hl * sqrt(2), no edge ramp."""
    if shape == "stamp":
        return (st["hl"] * F32(1.4143) + F32(1.0)).astype(F32)
    ext = st["hl"] * F32(REACH.get(shape, 1.0))
    return (ext + F32(0.5) * fw + F32(1.0)).astype(F32)


def natural_extent(shape, st, fw, k):
    return (st["hl"] * F32(natural_reach(shape, k)) + F32(0.5) * fw + F32(1.0)).astype(F32)


def build_table(ctx, shape, softness, st, natural=0.0):
    """(grid G, table float32 (rows, 4)) for the kernel.

    Vectorised: every (cell, stamp) pair is generated at once and sorted by cell with a
    stable sort, so each cell lists its stamps in stamp order, exactly as the per-stamp loop did
    (tests/test_perf_tables.py compares the two bit for bit)."""
    w, h = ctx.size
    n = len(st["x"])
    fw = edge_width(shape, softness, st)
    R = extent(shape, st, fw)
    if natural > 0:
        R = natural_extent(shape, st, fw, natural)
    rmax = float(R.max()) if n else 1.0
    G = int(max(1, min(64, w // max(1, int(math.ceil(2.0 * rmax))), int(math.ceil(math.sqrt(max(n, 1)) * 2)))))
    cs_x, cs_y = w / G, h / G
    base = G * G
    if n:
        xd = st["x"].astype(np.float64)
        yd = st["y"].astype(np.float64)
        Rd = R.astype(np.float64)
        x0 = np.floor((xd - Rd) / cs_x).astype(np.int64)
        x1 = np.floor((xd + Rd) / cs_x).astype(np.int64)
        y0 = np.floor((yd - Rd) / cs_y).astype(np.int64)
        y1 = np.floor((yd + Rd) / cs_y).astype(np.int64)
        # a span of G or more cells covers every column (row) once; a shorter one has distinct
        # residues mod G, so the set of cells is the same as the loop's sorted set
        nx = np.minimum(x1 - x0 + 1, G)
        ny = np.minimum(y1 - y0 + 1, G)
        cnt = nx * ny
        total = int(cnt.sum())
        kk = np.repeat(np.arange(n, dtype=np.int64), cnt)
        local = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        nxk = nx[kk]
        cx = (x0[kk] + local % nxk) % G
        cy = (y0[kk] + local // nxk) % G
        cell = cy * G + cx
        order = np.argsort(cell, kind="stable")
        ks = kk[order]
        counts = np.bincount(cell, minlength=base)
    else:
        total = 0
        ks = np.zeros(0, np.int64)
        counts = np.zeros(base, np.int64)
    tab = np.zeros((base + 2 * max(total, 1), 4), dtype=F32)
    tab[:base, 0] = np.cumsum(counts) - counts
    tab[:base, 1] = counts
    if total:
        r = base + 2 * np.arange(total)
        tab[r] = np.stack([st["x"][ks], st["y"][ks], st["c"][ks], st["s"][ks]], -1)
        tab[r + 1] = np.stack([st["hl"][ks], st["hw"][ks], st["v"][ks], ks.astype(F32)], -1)
    return G, tab


# --------------------------------------------------------------------------
# Shape evaluation (mirror of scatter.wgsl, vectorised over the texels of one stamp)


def sd_box(px, py, b):
    dx = np.abs(px) - b
    dy = np.abs(py) - b
    ox = np.maximum(dx, F32(0.0))
    oy = np.maximum(dy, F32(0.0))
    return (np.sqrt(ox * ox + oy * oy) + np.minimum(np.maximum(dx, dy), F32(0.0))).astype(F32)


def sd_star5(px, py, rad):
    """iq's star (MIT) with n = 5, m = 3."""
    an = PI / F32(5.0)
    en = PI / F32(3.0)
    acx, acy = np.cos(an).astype(F32), np.sin(an).astype(F32)
    ecx, ecy = np.cos(en).astype(F32), np.sin(en).astype(F32)
    ax = np.abs(px).astype(F32)
    ay = py
    two_an = (F32(2.0) * an).astype(F32)
    at = np.arctan2(ax, ay).astype(F32)
    bn = (at - two_an * np.floor(at / two_an) - an).astype(F32)
    ln = np.sqrt(ax * ax + ay * ay).astype(F32)
    qx = (ln * np.cos(bn)).astype(F32) - rad * acx
    qy = (ln * np.abs(np.sin(bn))).astype(F32) - rad * acy
    k = np.clip(-(qx * ecx + qy * ecy), F32(0.0), rad * acy / ecy).astype(F32)
    qx = qx + ecx * k
    qy = qy + ecy * k
    return (np.sqrt(qx * qx + qy * qy) * np.sign(qx)).astype(F32)


def sd_leaf(px, py, hl, hw):
    hl, hw = F32(hl), F32(hw)
    w = max(hw, F32(0.5))
    k = np.clip(F32(1.0) - F32(0.3) * px / hl, F32(0.6), F32(1.4)).astype(F32)
    qx = (np.abs(py) / k).astype(F32)
    qy = np.abs(px).astype(F32)
    r = F32((hl * hl + w * w) / (F32(2.0) * w))
    dd = F32(r - w)
    b = hl
    tip = (qy - b) * dd > qx * b
    d_tip = np.sqrt(qx * qx + (qy - b) * (qy - b))
    d_arc = np.sqrt((qx + dd) * (qx + dd) + qy * qy) - r
    d = (np.where(tip, d_tip, d_arc) * np.minimum(k, F32(1.0))).astype(F32)
    sx = np.clip(px, F32(-1.3) * hl, -hl).astype(F32)
    sw = max(F32(0.035) * hl, F32(0.5))
    ds = (np.sqrt((px - sx) * (px - sx) + py * py) - sw).astype(F32)
    return np.minimum(d, ds).astype(F32)


def _hk(seed_hash, idx, k):
    return F32(rng.u01(rng.hash2(np.uint32(seed_hash), np.uint32(idx), np.uint32(k))))


def sd_pebble(px, py, hl, seed_hash, idx):
    e = F32(1.0) + F32(0.45) * _hk(seed_hash, idx, 10)
    qx, qy = px, (py * e).astype(F32)
    r = np.sqrt(qx * qx + qy * qy).astype(F32)
    a = np.arctan2(qy, qx).astype(F32)
    f = (F32(1.0) + F32(0.09) * np.cos(F32(2.0) * a + TAU * _hk(seed_hash, idx, 11))
         + F32(0.06) * np.cos(F32(3.0) * a + TAU * _hk(seed_hash, idx, 12))
         + F32(0.03) * np.cos(F32(5.0) * a + TAU * _hk(seed_hash, idx, 13))).astype(F32)
    return ((r - F32(hl) * f) * F32(0.85)).astype(F32)


def chip_vertices(hl, seed_hash, idx):
    out = []
    for k in range(CHIP_N):
        u = F32(rng.u01(rng.hash3(np.uint32(seed_hash), np.uint32(idx), np.uint32(k), np.uint32(14))))
        u2 = F32(rng.u01(rng.hash3(np.uint32(seed_hash), np.uint32(idx), np.uint32(k), np.uint32(15))))
        a = F32(TAU * (F32(k) + F32(0.7) * (u - F32(0.5))) / F32(CHIP_N))
        r = F32(F32(hl) * (F32(0.5) + F32(0.5) * u2))
        out.append((F32(r * np.cos(a)), F32(r * F32(0.75) * np.sin(a))))
    return out


def sd_chip(px, py, hl, seed_hash, idx):
    vs = chip_vertices(hl, seed_hash, idx)
    vjx, vjy = vs[-1]
    d = ((px - vs[0][0]) ** 2 + (py - vs[0][1]) ** 2).astype(F32)
    s = np.ones_like(px, dtype=F32)
    for vix, viy in vs:
        ex, ey = F32(vjx - vix), F32(vjy - viy)
        wx, wy = (px - vix).astype(F32), (py - viy).astype(F32)
        t = np.clip((wx * ex + wy * ey) / max(ex * ex + ey * ey, F32(1e-12)), F32(0.0), F32(1.0)).astype(F32)
        bx, by = (wx - ex * t).astype(F32), (wy - ey * t).astype(F32)
        d = np.minimum(d, bx * bx + by * by).astype(F32)
        c1 = py >= viy
        c2 = py < vjy
        c3 = ex * wy > ey * wx
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        s = np.where(flip, -s, s).astype(F32)
        vjx, vjy = vix, viy
    return (s * np.sqrt(d)).astype(F32)


def _sd_ellipse(px, py, cx, cy, rx, ry):
    qx, qy = ((px - cx) / rx).astype(F32), ((py - cy) / ry).astype(F32)
    return ((np.sqrt(qx * qx + qy * qy) - F32(1.0)) * min(rx, ry)).astype(F32)


def sd_footprint(px, py, hl):
    hl = F32(hl)
    a = _sd_ellipse(px, py, F32(0.35) * hl, F32(0.06) * hl, F32(0.65) * hl, F32(0.37) * hl)
    b = _sd_ellipse(px, py, F32(-0.65) * hl, F32(0.0), F32(0.35) * hl, F32(0.29) * hl)
    k = F32(0.45) * hl
    h = np.clip(F32(0.5) + F32(0.5) * (b - a) / k, F32(0.0), F32(1.0)).astype(F32)
    return (b + (a - b) * h - k * h * (F32(1.0) - h)).astype(F32)


TUFT_BEND = 0.8     # tuft: a blade's tip sits up to TUFT_BEND / 2 x its length to the side


def sd_tuft(px, py, hl, hw, seed_hash, idx):
    """Grass tuft seen from above: 7 to 13 thin blades from the centre, each slightly curved (a
    parabola t = c s^2 in its own frame), tapering from half width hw to 15 % at the tip, longer
    towards +x (the lean). Distance to a blade: along the clamped arc coordinate, the parabola
    offset over its slope. Mirrors sd_tuft in scatter.wgsl."""
    one, half = F32(1.0), F32(0.5)
    sh, ix = np.uint32(seed_hash), np.uint32(idx)
    nb = int(rng.hash2(sh, ix, np.uint32(16)) % np.uint32(7)) + 7
    w0 = max(F32(hw), half)
    a0 = F32(TAU * _hk(seed_hash, idx, 17))
    d = np.full(np.shape(px), F32(1e9), dtype=F32)
    for k in range(nb):
        def hk3(j):
            return F32(rng.u01(rng.hash3(sh, ix, np.uint32(k), np.uint32(j))))
        a = F32(a0 + TAU * (F32(k) + F32(0.8) * (hk3(18) - half)) / F32(nb))
        ca, sa = F32(np.cos(a)), F32(np.sin(a))
        L = F32(F32(F32(hl) * (F32(0.8) + F32(0.2) * ca)) * (F32(0.45) + F32(0.55) * hk3(19)))
        c = F32(F32((hk3(20) - half) * F32(TUFT_BEND)) / L)
        s = (ca * px + sa * py).astype(F32)
        t = (ca * py - sa * px).astype(F32)
        sc = np.clip(s, F32(0.0), L).astype(F32)
        off = (t - c * sc * sc).astype(F32)
        slope = (F32(2.0) * c * sc).astype(F32)
        ds = (s - sc).astype(F32)
        dist = np.sqrt(ds * ds + off * off / (one + slope * slope)).astype(F32)
        wid = (w0 * (one - F32(0.85) * sc / L)).astype(F32)
        d = np.minimum(d, dist - wid).astype(F32)
    return d


def stamp_value(shape, profile, softness, px, py, hl, hw, v, seed_hash=0, idx=0):
    """Contribution of one stamp at local offsets (px, py) in texels."""
    one, zero, half = F32(1.0), F32(0.0), F32(0.5)
    if shape == "disc":
        d = (np.sqrt(px * px + py * py) - hl).astype(F32)
        rin = hl
    elif shape == "square":
        d = sd_box(px, py, hl)
        rin = hl
    elif shape == "line":
        qx = (np.abs(px) - np.maximum(hl - hw, zero)).astype(F32)
        ox = np.maximum(qx, zero)
        d = (np.sqrt(ox * ox + py * py) - hw).astype(F32)
        rin = hw
    elif shape == "star":
        d = sd_star5(px, py, hl)
        rin = (hl * F32(STAR_INNER)).astype(F32)
    elif shape == "leaf":
        d = sd_leaf(px, py, hl, hw)
        rin = max(F32(hw), F32(0.5))
    elif shape == "pebble":
        d = sd_pebble(px, py, hl, seed_hash, idx)
        rin = F32(hl * F32(0.6))
    elif shape == "chip":
        d = sd_chip(px, py, hl, seed_hash, idx)
        rin = F32(hl * F32(0.35))
    elif shape == "tuft":
        d = sd_tuft(px, py, hl, hw, seed_hash, idx)
        rin = max(F32(hw), F32(0.5))
    else:
        d = sd_footprint(px, py, hl)
        rin = F32(hl * F32(0.27))
    fw = np.maximum(F32(softness) * rin, one).astype(F32)
    e = np.clip(half - d / fw, zero, one).astype(F32)
    inner = np.clip(-d / rin, zero, one).astype(F32)
    if profile == "dome":
        e = (e * np.sqrt(np.clip(inner * (F32(2.0) - inner), zero, one))).astype(F32)
    elif profile == "cone":
        e = (e * inner).astype(F32)
    if shape == "line":
        t = (px / hl).astype(F32)
        e = (e * np.clip(one - t * t, zero, one)).astype(F32)
    return (v * e).astype(F32)


# --------------------------------------------------------------------------
# Natural stamps (outline = "natural"): mirror of natural_value() and its helpers in scatter.wgsl. q = local offset in half
# lengths, hl = half length in texels, asp = half width in half lengths, k = strength (1 at rough = 0.5). Nothing is ruled:
# - space bends at the size of the stamp and frays below it, by noise in the stamp's own frame, down to the texel;
# - chip: 5 to 8 sides, slanting or steep, and three faces on top, each face a little hollow or full, the edges between them
#   sharp in one place and worn in the next (a smooth minimum whose width changes); cone leaves the top pointed;
# - leaf: a bent midrib, two halves of unequal width, a crooked margin; the blade curls and puffs up between its side veins;
# - tuft: 14 to 25 blades of their own length, width, bend and height lying over one another, not one star;
# - line: a slightly bent stroke of uneven width, streaked along its length;
# - disc, pebble: a bent round, leaning and dented; square: some corners broken off; footprint: deeper under ball and heel.
# The functions return (signed distance in half lengths, height 0..1 for dome and cone, local x, local y).


def _st_noise(key, x, y, f, octaves, gain, hl):
    return noise(key, (x * F32(0.0625) + F32(0.5)).astype(F32), (y * F32(0.0625) + F32(0.5)).astype(F32), f * 16, F32(F32(16.0) * hl),
                 octaves, gain)


def _smin(a, b, m):
    h = (np.maximum(m - np.abs(a - b), F32(0.0)) / m).astype(F32)
    return (np.minimum(a, b) - h * h * m * F32(0.25)).astype(F32)


def _len(x, y):
    return np.sqrt(x * x + y * y).astype(F32)


def _dome(inner):
    return np.sqrt(inner * (F32(2.0) - inner)).astype(F32)


class _Draws:
    """A stamp's own random numbers."""

    def __init__(self, seed_hash, idx):
        self.s, self.i = U32(seed_hash), U32(idx)

    def u(self, c):
        return F32(rng.u01(rng.hash3(self.s, self.i, U32(c), U32(30))))

    def h3(self, j, c):
        return F32(rng.u01(rng.hash3(self.s, self.i, U32(j), U32(c))))


def _st_stone(qx, qy, gx, gy, key, dr, k, hl, cone):
    n = 5 + int(rng.hash3(dr.s, dr.i, U32(0), U32(31)) % U32(4))
    el = F32(1.0) + F32(0.45) * dr.u(1)
    gy = (gy * el).astype(F32)
    melt = (F32(0.02) + F32(0.10) * k * smooth(-0.05, 0.25, _st_noise(rng.hash_seed(key, 7), qx, qy, 2, 3, 0.5, hl))).astype(F32)
    e = (F32(1.25) - _len(gx, gy)).astype(F32)      # sides that nearly run parallel would make a needle: its point breaks off
    z = (F32(3.0) * e).astype(F32)
    for j in range(n):
        a = F32(TAU * (F32(j) + F32(0.8) * (dr.u(10 + j) - F32(0.5))) / F32(n))
        c, s = F32(np.cos(a)), F32(np.sin(a))
        t = (gy * c - gx * s).astype(F32)
        r = (F32(0.47) + F32(0.31) * dr.u(20 + j) - gx * c - gy * s - k * (F32(0.16) * dr.u(30 + j) - F32(0.05)) * t * t).astype(F32)
        u = dr.u(40 + j)
        steep = (F32(1.0) + F32(2.6) * u if u < F32(0.4) else F32(1.7) + F32(4.4) * u) * F32(1.15 if cone else 1.35)
        e = np.minimum(e, r)
        z = _smin(z, (steep * r).astype(F32), melt)
    slant = F32(1.1) if cone else F32(0.55)
    r2 = (gx * gx + gy * gy).astype(F32)
    for j in range(3):
        a, u = F32(TAU * dr.u(50 + j)), dr.u(55 + j)
        m = F32(0.10) + slant * u * u
        top = (F32(1.02) + F32(0.25) * m - m * (gx * F32(np.cos(a)) + gy * F32(np.sin(a)))
               - k * (F32(0.22) * dr.u(60 + j) - F32(0.06)) * r2).astype(F32)
        z = _smin(z, top, melt)
    return (-e / el).astype(F32), (z + F32(0.12) * k * _st_noise(rng.hash_seed(key, 5), qx, qy, 1, 10, 0.6, hl)).astype(F32), qx, qy


def _st_leaf(x, qy, asp, key, dr, k, hl, cone, softness):
    one, zero, half = F32(1.0), F32(0.0), F32(0.5)
    y = (qy - F32(0.45) * k * (dr.u(1) - half) * (x * x - F32(0.3))).astype(F32)
    side = y < zero
    t = np.clip(half * (x + one), zero, one).astype(F32)
    lobe = (np.power(t, F32(0.62) + F32(0.15) * dr.u(2)) * np.power(one - t, F32(0.80) + F32(0.25) * dr.u(3)) * F32(2.55)).astype(F32)
    line = np.full(x.shape, F32(0.37), F32)
    edge = np.where(side, *(_st_noise(rng.hash_seed(key, 1 + i), x, line, 3, 6, 0.5, hl) for i in (1, 0)))
    w = np.maximum(asp * lobe * (one + k * (F32(0.24) * (np.where(side, dr.u(5), dr.u(4)) - half) + F32(0.42) * edge)), F32(1e-4)).astype(F32)
    ay = np.abs(y)
    d = np.maximum((ay - w) * F32(0.8), np.abs(x) - one).astype(F32)
    sx = np.clip(x, F32(-1.38), F32(-0.96)).astype(F32)
    sw = np.maximum(F32(0.012) + F32(0.018) * (F32(-0.96) - sx), F32(0.6) / hl).astype(F32)      # its soft edge is never wider than the stem
    stem = ((_len(x - sx, y + half * k * (dr.u(6) - half) * np.minimum(x + one, zero) * F32(0.6)) - sw)
            * np.maximum(F32(softness) * asp / (F32(2.0) * sw), one)).astype(F32)
    ny = np.clip(ay / w, zero, one).astype(F32)
    v = ((x - F32(0.55) * ay / max(asp, F32(0.05)) * half) * F32(5.5) + F32(0.35) * side.astype(F32)
         + half * k * _st_noise(rng.hash_seed(key, 3), x, qy, 2, 2, 0.5, hl)).astype(F32)
    fv = (v - np.floor(v)).astype(F32)
    puff = (np.sqrt(np.maximum(F32(4.0) * fv * (one - fv), zero)) * ny * (one - F32(0.6) * ny)).astype(F32)
    rib = np.maximum(one - ay / (F32(0.035) * (F32(1.3) - t)), zero).astype(F32)
    lift = F32(0.36) * min(k, one) * (dr.u(9) - half)          # of two leaves that cross, one lies on top
    ridge, fold = (F32(0.88), F32(0.74)) if cone else (F32(0.76), F32(0.10))
    z = (lift + ridge - fold * ny + k * F32(0.32) * (dr.u(7) - F32(0.45)) * ny * ny + F32(0.14) * k * (dr.u(8) - half) * x + F32(0.16) * puff
         - F32(0.10) * rib + k * (F32(0.16) * _st_noise(rng.hash_seed(key, 4), x, qy, 2, 2, 0.5, hl)
                                  + F32(0.05) * _st_noise(rng.hash_seed(key, 5), x, qy, 9, 6, 0.65, hl))).astype(F32)
    return np.minimum(d, stem), np.where(stem < d, F32(0.66) + lift, z).astype(F32), x, y


def _st_tuft(qx, qy, asp, dr, k, hl, cone):
    one, zero, half = F32(1.0), F32(0.0), F32(0.5)
    nb = 14 + int(rng.hash2(dr.s, dr.i, U32(16)) % U32(12))
    a0 = F32(TAU * F32(rng.u01(rng.hash2(dr.s, dr.i, U32(17)))))
    d, z = np.full(qx.shape, F32(9.0), F32), np.zeros(qx.shape, F32)
    for j in range(nb):
        a = F32(a0 + TAU * (F32(j) + F32(2.2) * (dr.h3(j, 18) - half)) / F32(nb))
        ca, sa = F32(np.cos(a)), F32(np.sin(a))
        L = F32((F32(0.8) + F32(0.2) * ca) * (F32(0.30) + F32(0.70) * dr.h3(j, 19)))
        c = F32((dr.h3(j, 20) - half) * (F32(0.7) + half * k) / L)
        c3 = F32((dr.h3(j, 21) - half) * F32(0.7) * k / (L * L))
        gx = (qx - F32(0.22) * k * (dr.h3(j, 24) - half)).astype(F32)
        gy = (qy - F32(0.22) * k * (dr.h3(j, 25) - half)).astype(F32)
        s = (ca * gx + sa * gy).astype(F32)
        sc = np.clip(s, zero, L).astype(F32)
        off = (ca * gy - sa * gx - (c + c3 * sc) * sc * sc).astype(F32)
        slope = ((F32(2.0) * c + F32(3.0) * c3 * sc) * sc).astype(F32)
        ds = (s - sc).astype(F32)
        r = np.sqrt(ds * ds + off * off / (one + slope * slope)).astype(F32)
        rel = (sc / L).astype(F32)
        w = (max(asp, half / hl) * (F32(0.55) + F32(0.6) * dr.h3(j, 22)) * (one - F32(0.88) * rel * rel)
             * (F32(0.65) + F32(0.35) * np.minimum(rel * F32(4.0), one))).astype(F32)
        d = np.minimum(d, r - w).astype(F32)
        inside = np.clip(half + (w - r) * hl, zero, one).astype(F32)
        body = (one - (one if cone else F32(0.35)) * np.minimum(r / w, one)).astype(F32)
        z = np.maximum(z, inside * body * (F32(0.55) + F32(0.45) * dr.h3(j, 23)) * (one - half * rel)).astype(F32)
    return d, z, qx, qy


def natural_stamp(shape, profile, qx, qy, asp, hl, seed_hash, idx, k, softness=0.1):
    one, zero, half = F32(1.0), F32(0.0), F32(0.5)
    dr, cone = _Draws(seed_hash, idx), profile == "cone"
    with np.errstate(over="ignore"):
        key = rng.hash_seed(U32(seed_hash), U32(idx) + U32(77))
    if shape == "leaf":
        return _st_leaf(qx, qy, asp, key, dr, k, hl, cone, softness)
    if shape == "tuft":
        return _st_tuft(qx, qy, asp, dr, k, hl, cone)

    def nz(c, f, octaves, gain):
        return _st_noise(rng.hash_seed(key, c), qx, qy, f, octaves, gain, hl)

    if shape == "line":
        line = np.full(qx.shape, F32(0.37), F32)
        y = (qy - k * (F32(0.16) * (dr.u(1) - half) * (one - qx * qx) + F32(0.10) * _st_noise(rng.hash_seed(key, 1), qx, line, 1, 3, 0.45, hl))).astype(F32)
        w = (max(asp, half / hl) * np.maximum(one + k * F32(0.9) * _st_noise(rng.hash_seed(key, 2), qx, line, 3, 6, 0.6, hl), F32(0.2))).astype(F32)
        r = _len(np.maximum(np.abs(qx) - np.maximum(one - w, zero), zero), y)
        inner = np.clip(one - r / w, zero, one).astype(F32)
        streak = _st_noise(rng.hash_seed(key, 3), qx, (y * F32(12.0)).astype(F32), 2, 4, 0.6, F32(hl / F32(12.0)))
        z = _dome(inner) if profile == "dome" else inner
        return (r - w).astype(F32), (z * (F32(0.92) + half * k * streak)).astype(F32), qx, y
    bx, by, fx, fy = nz(1, 1, 2, 0.5), nz(2, 1, 2, 0.5), nz(3, 4, 6, 0.6), nz(4, 4, 6, 0.6)

    def bent(b, f):
        return (qx + k * (F32(b) * bx + F32(f) * fx)).astype(F32), (qy + k * (F32(b) * by + F32(f) * fy)).astype(F32)

    if shape == "chip":
        return _st_stone(qx, qy, *bent(0.18, 0.07), key, dr, k, hl, cone)
    grain, swell = nz(5, 2, 9, 0.6), nz(6, 1, 2, 0.5)
    if shape in ("disc", "pebble"):
        peb = shape == "pebble"
        gx, gy = bent(0.20, 0.02) if peb else bent(0.30, F32(0.045) + F32(0.05) * dr.u(5))
        el = one + F32(0.6 if peb else 0.15) * dr.u(1)
        r = (_len(gx, gy * el) / ((F32(0.86) + F32(0.2) * dr.u(6) if peb else F32(1.02)) * np.power(el, F32(0.4)))).astype(F32)      # stretched, not shrunk
        z = (one - np.minimum(r, one)).astype(F32)
        if profile == "dome":
            z = np.sqrt(np.maximum(one - np.power(np.minimum(r, one), F32(2.0) + F32(1.6) * dr.u(2)), zero)).astype(F32)
        a = F32(TAU * dr.u(3))
        lean = (F32(0.24) * dr.u(4) * (qx * F32(np.cos(a)) + qy * F32(np.sin(a)))).astype(F32)
        body = F32(0.97) + k * (F32(0.16 if peb else 0.24) * swell - half * lean + F32(0.06 if peb else 0.12) * grain)
        return ((r - one) / el).astype(F32), (z * body).astype(F32), qx, qy
    gx, gy = bent(0.12, 0.07)
    rin, shade = one, F32(0.92)
    if shape == "square":
        c = (gx > zero).astype(np.int64) + 2 * (gy > zero).astype(np.int64)
        u = np.array([dr.u(10 + i) for i in range(4)], F32)[c]
        m = (F32(0.35) + F32(0.3) * np.array([dr.u(20 + i) for i in range(4)], F32)[c]).astype(F32)
        d = np.maximum(sd_box(gx, gy, one), (m * np.abs(gx) + (one - m) * np.abs(gy) - one + F32(0.30) * k * u * u * u) * F32(1.35)).astype(F32)
    elif shape == "star":
        d, rin = sd_star5(gx, gy, one), F32(STAR_INNER)
    else:
        d, rin = sd_footprint(gx, gy, one), F32(0.27)

        def press(cx, cy, rx, ry):
            ex, ey = ((qx - F32(cx)) / F32(rx)).astype(F32), ((qy - F32(cy)) / F32(ry)).astype(F32)
            return np.exp(-(ex * ex + ey * ey)).astype(F32)

        shade = (F32(0.74) + F32(0.24) * np.maximum(press(0.38, 0.05, 0.42, 0.34), press(-0.68, 0.0, 0.30, 0.30))).astype(F32)
    inner = np.clip(-d / rin, zero, one).astype(F32)
    z = _dome(inner) if profile == "dome" else inner
    return d, (z * (shade + k * (F32(0.22) * swell + F32(0.12) * grain))).astype(F32), qx, qy


def natural_value(shape, profile, softness, px, py, hl, hw, v, seed_hash, idx, k):
    """(contribution, local x, local y) of one natural stamp at the local offsets (px, py) in texels."""
    one, zero = F32(1.0), F32(0.0)
    hl, hw, k = F32(hl), F32(hw), F32(k)
    d, z, ux, uy = natural_stamp(shape, profile, (px / hl).astype(F32), (py / hl).astype(F32), F32(hw / hl), hl, seed_hash, idx, k, softness)
    fw = max(F32(softness) * F32(inner_radius(shape, hl, hw)), one)
    e = np.clip(F32(0.5) - d * hl / fw, zero, one).astype(F32)
    if profile != "flat":
        z = np.where(z > F32(0.8), one - F32(0.2) * np.exp((F32(0.8) - np.maximum(z, zero)) * F32(5.0)), z)       # no flat tops
        e = (e * np.maximum(z, zero)).astype(F32)
    if shape == "line":
        e = (e * np.clip(one - ux * ux, zero, one)).astype(F32)
    reach = F32(natural_reach(shape, float(k)))
    near = px * px + py * py <= reach * reach * hl * hl
    return np.where(near, v * e, zero).astype(F32), ux, uy


def centre_read(img, x, y):
    """Bilinear, wrapped, at continuous texel position (x, y) (centres at +0.5); mirrors
    centre_read() in scatter.wgsl (a + (b - a) * w, x first)."""
    h, w = img.shape
    qx, qy = F32(x) - F32(0.5), F32(y) - F32(0.5)
    fx, fy = np.floor(qx), np.floor(qy)
    wx, wy = F32(qx - fx), F32(qy - fy)
    x0, y0 = int(fx) % w, int(fy) % h
    x1, y1 = (x0 + 1) % w, (y0 + 1) % h
    a, b, c, d = img[y0, x0], img[y0, x1], img[y1, x0], img[y1, x1]
    top = F32(a + (b - a) * wx)
    bot = F32(c + (d - c) * wx)
    return F32(top + (bot - top) * wy)


def stamp_size(ctx, p):
    """Side S of the box-reduced stamp: the largest stamp's diameter in texels times the grid,
    rounded up to a power of two, at least 16 per cell, at most the render size."""
    w = ctx.size[0]
    g = int(p["stamp_grid"])
    want = max(1, int(math.ceil(2.0 * float(p["size"]) * float(max(p["scale"])) * g)), 16 * g)
    return min(1 << (want - 1).bit_length(), w)


def reduce_stamp(img, S):
    """Box average to S x S (mirror of scatter_reduce.wgsl: row sums / f, then / f)."""
    img = np.asarray(img, dtype=F32)
    f = img.shape[0] // S
    if f == 1:
        return img
    x = img.reshape(S, f, S, f)
    out = np.zeros((S, S), dtype=F32)
    for j in range(f):
        row = np.zeros((S, S), dtype=F32)
        for i in range(f):
            row = (row + x[:, j, :, i]).astype(F32)
        out = (out + row / F32(f)).astype(F32)
    return (out / F32(f)).astype(F32)


def stamp_image(img, g, seed_hash, idx, qx, qy, hl):
    """Stamp image value at local offsets (qx, qy) (texels) of stamp idx; mirrors stamp_image()."""
    S = img.shape[0]
    two_hl = F32(2.0) * F32(hl)
    ux = (qx / two_hl + F32(0.5)).astype(F32)
    uy = (qy / two_hl + F32(0.5)).astype(F32)
    inside = (ux >= 0) & (ux <= 1) & (uy >= 0) & (uy <= 1)
    cs = F32(S) / F32(g)
    cell = int(rng.hash2(np.uint32(seed_hash), np.uint32(idx), np.uint32(8))) % (g * g) if g > 1 else 0
    ox, oy = F32(F32(cell % g) * cs), F32(F32(cell // g) * cs)
    cx = (ox + ux * (cs - F32(1.0))).astype(F32)
    cy = (oy + uy * (cs - F32(1.0))).astype(F32)
    fx, fy = np.floor(cx), np.floor(cy)
    wx, wy = (cx - fx).astype(F32), (cy - fy).astype(F32)
    x0 = np.clip(fx.astype(np.int64), 0, S - 1)
    y0 = np.clip(fy.astype(np.int64), 0, S - 1)
    x1 = np.clip(fx.astype(np.int64) + 1, 0, S - 1)
    y1 = np.clip(fy.astype(np.int64) + 1, 0, S - 1)
    a, b, c, d = img[y0, x0], img[y0, x1], img[y1, x0], img[y1, x1]
    top = (a + (b - a) * wx).astype(F32)
    bot = (c + (d - c) * wx).astype(F32)
    v = (top + (bot - top) * wy).astype(F32)
    return np.where(inside, v, F32(0.0)).astype(F32)


def render_stamps(ctx, shape, profile, softness, combine, st, *, density=None, value_from=None,
                  stamp=None, grid=1, seed_hash=0, natural=0.0):
    """Reference render: loops stamps in index order over each stamp's bounding box.

    density / value_from: full-size Gray arrays read at each stamp's centre; stamp: the reduced
    stamp image (replaces the built-in shape)."""
    w, h = ctx.size
    W, H = F32(w), F32(h)
    acc = np.zeros((h, w), dtype=F32)
    best = np.zeros((h, w), dtype=F32)
    ids = np.zeros((h, w), dtype=np.uint32)
    uv = np.zeros((h, w, 2), dtype=F32)
    fw = edge_width(shape, softness, st)
    R = extent("stamp" if stamp is not None else shape, st, fw)
    if natural > 0:
        R = natural_extent(shape, st, fw, natural)
    for k in range(len(st["x"])):
        v = st["v"][k]
        if density is not None:
            u = rng.u01(rng.hash2(np.uint32(seed_hash), np.uint32(k), np.uint32(7)))
            if not u < centre_read(density, st["x"][k], st["y"][k]):
                continue
        if value_from is not None:
            v = F32(v * centre_read(value_from, st["x"][k], st["y"][k]))
        cx, cy, r = float(st["x"][k]), float(st["y"][k]), float(R[k])
        xs = np.arange(int(math.floor(cx - r - 1)), int(math.ceil(cx + r + 1)) + 1)
        ys = np.arange(int(math.floor(cy - r - 1)), int(math.ceil(cy + r + 1)) + 1)
        xs = np.unique(np.mod(xs, w)) if len(xs) < w else np.arange(w)
        ys = np.unique(np.mod(ys, h)) if len(ys) < h else np.arange(h)
        dx = (xs.astype(F32) + F32(0.5)) - st["x"][k]
        dy = (ys.astype(F32) + F32(0.5)) - st["y"][k]
        dx = (dx - W * np.floor(dx / W + F32(0.5))).astype(F32)
        dy = (dy - H * np.floor(dy / H + F32(0.5))).astype(F32)
        DX, DY = np.meshgrid(dx, dy, indexing="xy")
        c, s = st["c"][k], st["s"][k]
        px = (c * DX + s * DY).astype(F32)
        py = (-s * DX + c * DY).astype(F32)
        ux, uy = (px / st["hl"][k]).astype(F32), (py / st["hl"][k]).astype(F32)
        if natural > 0:
            val, ux, uy = natural_value(shape, profile, softness, px, py, st["hl"][k], st["hw"][k], v, seed_hash, k, natural)
        elif stamp is not None:
            val = (v * stamp_image(stamp, grid, seed_hash, k, px, py, st["hl"][k])).astype(F32)
        else:
            val = stamp_value(shape, profile, softness, px, py, st["hl"][k], st["hw"][k], v,
                              seed_hash, k)
        sub = np.ix_(ys, xs)
        if combine == "add":
            acc[sub] = (acc[sub] + val).astype(F32)
        take = val > best[sub]
        best[sub] = np.where(take, val, best[sub])
        ids[sub] = np.where(take, np.uint32(k + 1), ids[sub])
        for c_, comp in enumerate((ux, uy)):
            cur = uv[..., c_][sub]
            uv[..., c_][sub] = np.where(take, comp, cur)
    out = acc if combine == "add" else best
    return out, ids, uv


# --------------------------------------------------------------------------
# Node-level stamp parameters (shared by node passes() and the references)


def scatter_stamps(ctx, p, has_stamp=False):
    size = F32(p["size"])                   # texels
    slo, shi = p["scale"]
    shape = "disc" if has_stamp else p["shape"]   # a stamp image: round-stamp sizes, no aspect
    aspect = F32(p["aspect"])

    def half_len(hs, _hl):
        return (size * _lerp(slo, shi, hs)).astype(F32)

    def half_wid(_hs, _hl, hl):
        return (hl * aspect).astype(F32) if shape in WIDTH_SHAPES else hl

    vlo, vhi = p["value"]
    return make_stamps(ctx, p["seed"], int(p["count"]), shape, half_len=half_len,
                       half_wid=half_wid, angle_deg=p["angle"], spread_deg=p["angle_spread"],
                       value_lo=vlo, value_hi=vhi, evenness=float(p["evenness"]))


def scatter(ctx, inputs, p):
    stamp = inputs.get("stamp")
    st = scatter_stamps(ctx, p, stamp is not None)
    if stamp is not None:
        stamp = reduce_stamp(stamp, stamp_size(ctx, p))
    out, ids, uv = render_stamps(ctx, p["shape"], p["profile"], p["softness"], p["combine"], st,
                             density=inputs.get("density"), value_from=inputs.get("value_from"),
                             stamp=stamp, grid=int(p["stamp_grid"]),
                             seed_hash=int(rng.hash_seed(ctx.seed, p["seed"])),
                             natural=0.0 if stamp is not None else natural_strength(p))
    return {"height": out, "id": ids, "uv": uv}


def scatter_ranges(params):
    hi = max(params["value"])
    uv = (-UV_REACH, UV_REACH)
    if params["combine"] == "add":
        return {"height": (0.0, hi * float(params["count"])), "uv": uv}
    return {"height": (0.0, hi), "uv": uv}


# |uv| of the winning stamp: its shape reach (at most 1.414 for square and stamp images) plus the
# edge ramp and the 1-texel widening of tiny stamps, over the half length (at least 1 texel)
UV_REACH = 4.0
