"""Hairlines, bucket table and numpy reference for scratches version 3
(patina/tex/wgsl/pattern/scratches.wgsl).

How it works:

- The host draws `count` strokes from the node's stream (centre, angle, length) and, per
  stroke, `bundle_size` hairlines from a sub-stream (offset across and along the stroke, fan
  angle, length within +-30 %, width, depth, bend, breakup hash). With bundle_size 1 the one
  hairline is the stroke itself (no offset, no fan, no length variation).
- rough (k = 2 rough, 0 = off): each hairline bows by up to 1.5 % k of its length; along it the
  centre line wanders by up to 0.3 k of width / 2 (over 10 widths or more, as a tool does) and the pressure
  changes (depth down to 1 - 0.4 k, width +-0.2 k, all a fifth wider so that the strokes stay as strong on average); the groove's lowest line sits off centre; one noise per texel tears
  the sides; grooves wider than about 4 texels get drag lines along their floor (profile v; a round fold keeps soft
  sides and a smooth floor).
- Hairlines thinner than MIN_HALF texels are widened to it and dimmed by the same factor, as
  scatter does, so thin lines keep their average darkness at every resolution.
- Bucketing: a G x G grid of cells. Each hairline is walked along its (bent) centre line in
  steps of half a cell, and every cell within reach of a step point lists it, so a long thin
  line lands only in the cells it crosses (not in every cell of its bounding circle).
- Table (vec4 rows): [0, G*G) = (start, count, 0, 0) per cell into the index list; then the
  index list, four hairline indices per row; then three rows per hairline:
  (x, y, cos, sin) in texels, (hl, hw, depth, bend) in texels, (stroke cx, stroke cy,
  breakup hash >> 8, stroke index). The hash is stored as an exact float of its top 24 bits
  (not as raw f32 bits: a NaN bit pattern is not guaranteed to survive a float load).
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise
from patina.tex.reference.scatter import MIN_HALF, centre_read

F32 = np.float32
MAX_HAIRLINES = 40000
BREAKUP_SCALE = 0.02     # breakup stretches, fraction of the tile width
PROFILES = ("v", "round")
REACH = 0.9             # most half widths, times k, that rough moves a groove's side outwards


def path_terms(ctx, p):
    """(length one bend of the path takes, how far it wanders), texels; from the width asked for, not the
    widened one of a thin line, so that the path is the same at every size."""
    w = F32(ctx.size[0])
    return F32(max(F32(BREAKUP_SCALE) * w, F32(10.0) * F32(p["width"]))), F32(F32(0.5) * F32(p["width"]) * F32(p["rough"]))


def edge_cells(ctx, p) -> int:
    """Cells per tile of the noise that tears the sides: 1.5 widths each."""
    return int(min(max(round(ctx.size[0] / (1.5 * max(float(p["width"]), 1e-3))), 8), 1024))


def _lerp(a, b, t):
    return (F32(a) + (F32(b) - F32(a)) * t).astype(F32)


def hairlines(ctx, p):
    """Hairline arrays (float32 unless noted), one entry per hairline, stroke-major order."""
    w, h = ctx.size
    W, H = F32(w), F32(h)
    n, b = int(p["count"]), int(p["bundle_size"])
    s = rng.hash_seed(ctx.seed, p["seed"])
    hs = rng.hash_seed(s, 1)
    i = np.arange(n, dtype=np.uint32)

    def sk(k):
        return rng.u01(rng.hash2(s, i, np.uint32(k))).astype(F32)

    sx = (sk(0) * W).astype(F32)
    sy = (sk(1) * H).astype(F32)
    sang = (F32(p["angle"]) + (sk(2) - F32(0.5)) * F32(p["angle_spread"])).astype(F32)
    llo, lhi = p["length"]
    slen = _lerp(llo, lhi, sk(3))                         # fraction of the tile
    k = np.arange(n * b, dtype=np.uint32)
    stroke = (k // np.uint32(b)).astype(np.int64)

    def hk(j):
        return rng.u01(rng.hash2(hs, k, np.uint32(j))).astype(F32)

    length = slen[stroke]
    ang = sang[stroke]
    across = np.zeros(n * b, F32)
    along = np.zeros(n * b, F32)
    if b > 1:
        length = (length * (F32(1.0) + F32(0.3) * (F32(2.0) * hk(3) - F32(1.0)))).astype(F32)
        across = ((hk(0) - F32(0.5)) * F32(p["bundle_width"])).astype(F32)            # texels
        along = ((hk(1) - F32(0.5)) * F32(0.5) * length * W).astype(F32)             # texels
        ang = (ang + (F32(2.0) * hk(2) - F32(1.0)) * F32(p["fan"])).astype(F32)
    rad = (ang * F32(0.017453292)).astype(F32)
    c = np.cos(rad).astype(F32)
    sn = np.sin(rad).astype(F32)
    hl = (F32(0.5) * length * W).astype(F32)
    width = (F32(p["width"]) * _lerp(F32(1.0) - F32(p["width_var"]), 1.0, hk(4))).astype(F32)
    hw = (F32(0.5) * width).astype(F32)
    dlo, dhi = p["depth"]
    depth = _lerp(dlo, dhi, hk(5))
    bend = (F32(p["curve"]) * F32(0.25) * length * W * (F32(2.0) * hk(6) - F32(1.0))).astype(F32)
    if p["rough"] > 0:
        bend = (bend + F32(F32(0.03) * F32(p["rough"])) * length * W * (F32(2.0) * hk(8) - F32(1.0))).astype(F32)
    hb = (rng.hash2(hs, k, np.uint32(7)) >> np.uint32(8)).astype(np.uint32)
    # widen thin hairlines, dim by the same factor (resolution-stable average)
    hl_e = np.maximum(hl, F32(MIN_HALF)).astype(F32)
    hw_e = np.maximum(hw, F32(MIN_HALF)).astype(F32)
    depth = (depth * (hw / hw_e) * (np.minimum(hl, hl_e) / hl_e)).astype(F32)
    # centre: stroke centre + (along, across) in the stroke's own frame, wrapped into the tile
    scs, ssn = c, sn
    if b > 1:
        sr = (sang[stroke] * F32(0.017453292)).astype(F32)
        scs, ssn = np.cos(sr).astype(F32), np.sin(sr).astype(F32)
    x = (sx[stroke] + scs * along - ssn * across).astype(F32)
    y = (sy[stroke] + ssn * along + scs * across).astype(F32)
    x = (x - W * np.floor(x / W)).astype(F32)
    y = (y - H * np.floor(y / H)).astype(F32)
    return {"x": x, "y": y, "c": c, "s": sn, "hl": hl_e, "hw": hw_e, "depth": depth, "bend": bend,
            "scx": sx[stroke], "scy": sy[stroke], "hb": hb, "stroke": stroke, "k": 2.0 * float(p["rough"]), "wander": float(path_terms(ctx, p)[1])}


def grid_size(w):
    return int(max(1, min(64, w // 4)))


def unique_sorted(a):
    """np.unique(a) for a 1-D integer array: sort, then drop repeats. Same result, but many times
    faster than numpy 2's hash-based np.unique on millions of keys."""
    a = np.sort(a)
    return a[np.concatenate(([True], a[1:] != a[:-1]))] if len(a) else a


def build_table(ctx, hlines):
    """(grid G, table float32 (rows, 4)) for scratches.wgsl."""
    w, h = ctx.size
    G = grid_size(w)
    cs = w / G
    n = len(hlines["x"])
    cell_ids = []
    if n:
        step = cs / 2.0
        hl = hlines["hl"].astype(np.float64)
        nst = np.ceil(2.0 * hl / step).astype(np.int64) + 1
        total = int(nst.sum())
        hid = np.repeat(np.arange(n), nst)
        first = np.repeat(np.cumsum(nst) - nst, nst)
        j = np.arange(total) - first
        t = np.clip(-1.0 + 2.0 * j / np.maximum(nst[hid] - 1, 1), -1.0, 1.0)
        lx = t * hl[hid]
        ly = hlines["bend"].astype(np.float64)[hid] * (1.0 - t * t)
        c = hlines["c"].astype(np.float64)[hid]
        s = hlines["s"].astype(np.float64)[hid]
        px = hlines["x"].astype(np.float64)[hid] + c * lx - s * ly
        py = hlines["y"].astype(np.float64)[hid] + s * lx + c * ly
        # reach: half width + 1 texel + the distance from a texel to its nearest step point
        # (half a step along, slope of the bend at most 1, so step / 2 * sqrt 2)
        m = hlines["hw"].astype(np.float64)[hid] * (1.0 + REACH * hlines["k"]) + hlines["wander"] + 1.0 + 0.75 * step
        x0 = np.floor((px - m) / cs).astype(np.int64)
        x1 = np.floor((px + m) / cs).astype(np.int64)
        y0 = np.floor((py - m) / cs).astype(np.int64)
        y1 = np.floor((py + m) / cs).astype(np.int64)
        # Each step point lists the cells (x0..x1, y0..y1) it reaches, as (cell * n + hairline) keys;
        # the table needs the distinct keys in order. Sheet speed fix, same keys as listing every cell
        # of every step point and sorting them: a step point whose cell range equals the previous step
        # point's of the same hairline adds nothing and is dropped first; the cell index wraps with
        # & (G - 1) when G is a power of two (the same integers as % G, negative ones included); a key
        # equal to the one before it in the same sweep is dropped before the sort; the keys fit int32
        # (G * G * n < 2**31 for G <= 64 and n <= MAX_HAIRLINES), which sorts faster.
        same = np.zeros(len(hid), bool)
        same[1:] = ((hid[1:] == hid[:-1]) & (x0[1:] == x0[:-1]) & (x1[1:] == x1[:-1])
                    & (y0[1:] == y0[:-1]) & (y1[1:] == y1[:-1]))
        keep = ~same
        x0, y0, hk = x0[keep], y0[keep], hid[keep]
        ex, ey = x1[keep] - x0, y1[keep] - y0
        span = int(max(ex.max(), ey.max())) + 1
        kt = np.int32 if G * G * n + n < 2 ** 31 else np.int64
        x0m, y0m = (x0 % G).astype(kt), (y0 % G).astype(kt)
        hk = hk.astype(kt)
        exmin, eymin = int(ex.min()), int(ey.min())
        wrap = (lambda v: v & kt(G - 1)) if G & (G - 1) == 0 else (lambda v: v % kt(G))
        for dy in range(span):
            for dx in range(span):
                if dx <= exmin and dy <= eymin:
                    k = (wrap(y0m + kt(dy)) * kt(G) + wrap(x0m + kt(dx))) * kt(n) + hk
                else:
                    ok = (ex >= dx) & (ey >= dy)
                    k = (wrap(y0m[ok] + kt(dy)) * kt(G) + wrap(x0m[ok] + kt(dx))) * kt(n) + hk[ok]
                if len(k) > 1:
                    k = k[np.concatenate(([True], k[1:] != k[:-1]))]
                cell_ids.append(k)
        key = unique_sorted(np.concatenate(cell_ids))
        cells, hairs = key // n, key % n
    else:
        cells = hairs = np.zeros(0, np.int64)
    counts = np.bincount(cells, minlength=G * G)
    starts = np.cumsum(counts) - counts
    nidx = len(hairs)
    idx_rows = max(1, (nidx + 3) // 4)
    base_rec = G * G + idx_rows
    tab = np.zeros((base_rec + 3 * max(n, 1), 4), dtype=F32)
    tab[:G * G, 0] = starts
    tab[:G * G, 1] = counts
    flat = np.zeros(idx_rows * 4, dtype=F32)
    flat[:nidx] = hairs
    tab[G * G:base_rec] = flat.reshape(idx_rows, 4)
    if n:
        r = base_rec + 3 * np.arange(n)
        tab[r] = np.stack([hlines["x"], hlines["y"], hlines["c"], hlines["s"]], -1)
        tab[r + 1] = np.stack([hlines["hl"], hlines["hw"], hlines["depth"], hlines["bend"]], -1)
        tab[r + 2] = np.stack([hlines["scx"], hlines["scy"], hlines["hb"].astype(F32),
                               hlines["stroke"].astype(F32)], -1)
    return G, tab


def _smoothstep(a, b, x):
    t = np.clip((x - F32(a)) / (F32(b) - F32(a)), F32(0.0), F32(1.0)).astype(F32)
    return (t * t * (F32(3.0) - F32(2.0) * t)).astype(F32)


def _along(hb, x, stream):
    """Smooth random value 0..1 along a hairline (sc_along in the shader)."""
    f = np.floor(x)
    t = (x - f).astype(F32)
    k = np.maximum(f, 0).astype(np.uint32)
    a = rng.u01(rng.hash2(np.uint32(hb), k, np.uint32(stream))).astype(F32)
    b = rng.u01(rng.hash2(np.uint32(hb), k + np.uint32(1), np.uint32(stream))).astype(F32)
    return (a + (b - a) * (t * t * (F32(3.0) - F32(2.0) * t))).astype(F32)


def hairline_value(px, py, hl, hw, depth, bend, hb, taper, breakup, breakup_len, profile="v", k=0.0, fine=0.0,
                   bend_len=1.0, wander=0.0):
    """Contribution of one hairline at local offsets (px along, py across), texels; mirrors
    hairline() in scratches.wgsl."""
    one, zero = F32(1.0), F32(0.0)
    t = (px / hl).astype(F32)
    inside = (t >= F32(-1.0)) & (t <= one)
    tt = (t * t).astype(F32)
    yb = (py - bend * (one - tt)).astype(F32)
    u = ((t + one) * F32(0.5)).astype(F32)
    env = (one - tt + ((one - u * u) - (one - tt)) * F32(taper)).astype(F32)
    env = np.where(inside, env, zero).astype(F32)
    width = (hw * np.sqrt(np.maximum(env, zero))).astype(F32)
    k = F32(k)
    if k > 0:
        near = np.abs(yb) <= hw * (one + F32(REACH) * k) + wander
        x = np.maximum((px + hl) / bend_len, zero).astype(F32)
        half = F32(0.5)
        yb = (yb - wander * ((_along(hb, x, 21) - half) + F32(0.2) * (_along(hb, x * F32(2.7), 22) - half))).astype(F32)
        press = _along(hb, x * F32(0.7), 23)
        torn = (F32(0.2) if profile == "round" else F32(0.7)) * fine
        width = (width * np.maximum(one + F32(0.2) * min(k, one) + k * (F32(0.4) * (press - half) + torn), F32(0.2))).astype(F32)
        width = np.where(near, width, zero).astype(F32)
    e = np.where(width > zero, np.clip(one - np.abs(yb) / np.maximum(width, F32(1e-30)), zero, one),
                 zero).astype(F32)
    if k > 0:
        m = min(k, one)
        lean = F32(F32(F32(0.9) * m) * (rng.u01(rng.hash2(np.uint32(hb), np.uint32(1), np.uint32(24))) - half))
        c = (yb / np.maximum(width, F32(1e-30)) + lean / F32(3.0)).astype(F32)       # its weight stays on the line
        e = np.where(width > zero, np.clip(np.minimum((one + c) / (one + lean), (one - c) / (one - lean)), zero, one),
                     zero).astype(F32)
        wide = F32(m * F32(np.clip(half * hw - one, zero, one)))
        if wide > 0 and profile == "v":
            e = np.minimum(e * (one + F32(F32(0.5) * wide) * (half - _along(hb, F32(4.0) * (np.clip(c, -one, one) + one)
                                                          + F32(1.5) * _along(hb, x * F32(0.5), 26), 25))), one).astype(F32)
        e = (e * (one - F32(F32(0.4) * m) * (one - press))).astype(F32)
    if profile == "round":
        c = (one - e).astype(F32)
        e = ((one - c * c) * (one - c * c)).astype(F32)
        e = np.where(width > zero, np.where(c < one, e, zero), zero).astype(F32)
    if breakup > 0.0:
        sx = ((px + hl) / F32(breakup_len)).astype(F32)
        f = np.floor(sx)
        fr = (sx - f).astype(F32)
        k0 = np.maximum(f, 0).astype(np.uint32)
        a = rng.u01(rng.hash2(np.uint32(hb), k0, np.uint32(9))).astype(F32)
        b = rng.u01(rng.hash2(np.uint32(hb), k0 + np.uint32(1), np.uint32(9))).astype(F32)
        nz = (a + (b - a) * fr).astype(F32)
        e = (e * (one - F32(breakup) * _smoothstep(0.4, 0.7, nz))).astype(F32)
    return (depth * env * e).astype(F32)


def scratches(ctx, inputs, p):
    w, h = ctx.size
    W, H = F32(w), F32(h)
    hlns = hairlines(ctx, p)
    s = rng.hash_seed(ctx.seed, p["seed"])
    density = inputs.get("density")
    out = np.zeros((h, w), dtype=F32)
    keep = {}
    blen = F32(BREAKUP_SCALE) * W
    fine = np.zeros((h, w), F32)
    if hlns["k"] > 0:
        u, v = np.meshgrid(((np.arange(w, dtype=F32) + F32(0.5)) / W).astype(F32), ((np.arange(h, dtype=F32) + F32(0.5)) / H).astype(F32))
        fine = noise(rng.hash_seed(s, 61), u, v, edge_cells(ctx, p), W, 6, 0.7)
    for k in range(len(hlns["x"])):
        st = int(hlns["stroke"][k])
        if density is not None:
            if st not in keep:
                u = rng.u01(rng.hash2(np.uint32(s), np.uint32(st), np.uint32(7)))
                keep[st] = bool(u < centre_read(density, hlns["scx"][k], hlns["scy"][k]))
            if not keep[st]:
                continue
        cx, cy = float(hlns["x"][k]), float(hlns["y"][k])
        r = float(hlns["hl"][k]) + abs(float(hlns["bend"][k])) + float(hlns["hw"][k]) * (1.0 + REACH * hlns["k"]) + hlns["wander"] + 2.0
        xs = np.arange(int(math.floor(cx - r)), int(math.ceil(cx + r)) + 1)
        ys = np.arange(int(math.floor(cy - r)), int(math.ceil(cy + r)) + 1)
        xs = np.unique(np.mod(xs, w)) if len(xs) < w else np.arange(w)
        ys = np.unique(np.mod(ys, h)) if len(ys) < h else np.arange(h)
        dx = (xs.astype(F32) + F32(0.5)) - hlns["x"][k]
        dy = (ys.astype(F32) + F32(0.5)) - hlns["y"][k]
        dx = (dx - W * np.floor(dx / W + F32(0.5))).astype(F32)
        dy = (dy - H * np.floor(dy / H + F32(0.5))).astype(F32)
        DX, DY = np.meshgrid(dx, dy, indexing="xy")
        c, sn = hlns["c"][k], hlns["s"][k]
        px = (c * DX + sn * DY).astype(F32)
        py = (-sn * DX + c * DY).astype(F32)
        val = hairline_value(px, py, hlns["hl"][k], hlns["hw"][k], hlns["depth"][k], hlns["bend"][k],
                             hlns["hb"][k], p["taper"], p["breakup"], blen, p["profile"], hlns["k"], fine[np.ix_(ys, xs)],
                             *path_terms(ctx, p))
        sub = np.ix_(ys, xs)
        out[sub] = np.maximum(out[sub], val)
    return {"out": out}


def check_count(p):
    """count x bundle_size must stay within MAX_HAIRLINES (E205 otherwise)."""
    n = int(p["count"]) * int(p["bundle_size"])
    if n > MAX_HAIRLINES:
        return (f"count x bundle_size = {p['count']} x {p['bundle_size']} = {n} hairlines; at most "
                f"{MAX_HAIRLINES} are allowed")
    return None
