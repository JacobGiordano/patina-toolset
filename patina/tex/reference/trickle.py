"""numpy reference for the trickle node (patina/tex/wgsl/filter/trickle_walk.wgsl, then
filter/trickle_draw.wgsl).

Thin runs (rain, rust, resin, oil) that trickle one way out of a source mask. Unlike smear and
seep, a run does not keep its source's width: it is a line of its own that starts narrow at the
source's lower edge, widens and strengthens over its first fade_in, then narrows and fades to its tip, wanders a
little sideways, and runs next to it can drift together and merge.

Coordinates: ``a`` across the flow, ``t`` along it (texels; ``direction`` maps them to the image:
down a = x, t = y; up a = x, t = H - 1 - y; right a = y, t = x; left a = y, t = W - 1 - x).
``Na``/``Nt`` = size across/along. Lengths arrive in texels (of the tile width).

Lanes: ``n = clamp(round(Na / spacing), 1, 1024)`` lanes across, each ``lw = Na / n`` wide.
Lane k (stream s = hash_seed(seed, node seed), r_i(k) = u01(hash2(hash_seed(s, i), k, 0))):

- it carries runs when ``r_1 < chance``;
- centre line ``c_k(t) = lw (k + 0.5 + 0.7 (r_2 - 0.5)) + meander * m_k(tf)``, tf = (t + 0.5) / Nt,
  ``m = 0.65 (2 V(s6; (k + 0.5) / n, tf; max(n // 3, 1) x 4 cells) - 1)
  + 0.35 (2 v(s7; k, tf; 16 cells) - 1)``: a drift shared with the neighbouring lanes (so they
  come together and merge) plus a small wiggle of its own; V and v are smooth value noise
  (cubic fade) on whole cell counts, so the lines tile;
- width factor ``wf = 1 - 0.6 variation r_3``, strength ``sf = 1 - 0.7 variation r_4``.

Pass 1 (walk), one invocation per lane, along t (tiling: from -Nt, so runs wrap in from the
previous tile; strip down/up: from 0): the source is read bilinearly across at ``c_k(t)``; it
counts above 0.5. Below the source's last row ``te`` a run starts: ``D = t - te`` (texels), its
length ``Lr = max(length * (1 - 0.8 variation v(s5; k, tfe; 3 cells)) * length_by(c_k(te), te), 1)``
(length_by read at the exit, 1 when unbound). The table holds (D, Lr) per (lane, t); D = 0 inside
the source, -1 where no run reaches (no source above within Lr, or the lane is dry).

start="along": the table is the same, but a run starts at chosen rows instead of below the source.
Lane k's along axis is cut into ``ncell = clamp(round(Nt / length), 1, Nt)`` cells shifted by
``floor(r_9 Nt)`` rows (integer cell bounds, ``_cell_of``); cell c fires when
``u01(hash2(hash_seed(s, 10), k, c)) < chance`` and its run starts on the j-th of the cell's rows that
are inside the source, ``j = floor(u01(hash2(hash_seed(s, 11), k, c)) * count)``. D counts from that
row (the run is drawn over the source too); there is no dry-lane test (r_1).

Pass 2 (draw), per texel, over the lanes within reach (host: ``nscan``): for a lane with D >= 1,
``s = D / Lr``, ``g = smoothstep01(s / max(fade_in, 1e-4))``, full width ``wid = width wf (0.3 + 0.7 g)
(1 - taper s)``, ``hw = wid / 2``, drawn at least 0.75 texel wide (``hwe``) and fainter by
``hw / hwe``; across distance ``d`` (periodic in a); profile ``q = clamp(1 - |d| / hwe)``,
``q^2 (3 - 2 q)``; ``v = sf (1 - s)^falloff (0.25 + 0.75 g) (hw / hwe) prof``.
out ``= 1 - prod(1 - v)``. halo: the same runs ``halo`` times as wide (at least one texel),
without the thin-line dimming. along: s of the strongest run (0 where none), id: 1 + its lane.

rough (0 = everything above exactly): every edge sends runs of its own, nothing is drawn with one line.
- ``r_1, r_3, r_4, r_5`` are drawn per run instead of per lane: hash2(.., k, e), e = 1 + the sixteenth of the tile (shifted
  by ``r_12`` per lane) that the run's exit row lies in (``start_key``; 0 with rough=0). From edges a run starts only on the last
  row of a source and ends (its ``Lr``) at the next row below it that sends a run of its own (``rough_starts``) instead of being
  cut off there; edges that stay dry let it pass.
- the centre line gets ``0.4 rough meander (2 v(s13; 110 cells) - 1)``, the width factor ``rough (0.24 (2 v(s14; 70) - 1)
  + 0.12 (2 v(s15; 230) - 1))``, the strength ``1 + rough (0.45 - 0.9 v(s16; 48))`` (clamped at 1);
  runs shorter than twice their width fade out (``smooth(Lr / 2 width)``).
- frayed sides: one fractal noise per texel (cells 1.4 widths across, four times as long along the flow), added to |d| as
  ``2.2 rough N`` half widths (halo: 0.6 of that).
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference import fractal, rng

F32 = np.float32
DIRECTIONS = ("down", "up", "right", "left")
STARTS = ("edge", "along")
STRETCH = 16     # rough: exits this share of the tile apart along the flow send runs of their own


def vertical(direction: str) -> bool:
    return direction in ("down", "up")


def lane_plan(params, size):
    """(lanes, lane width in texels, nscan) for the shader params (lengths in texels)."""
    w, h = size
    na = w if vertical(params["direction"]) else h
    sp = float(np.float32(params["spacing"]))
    n = int(min(max(round(na / max(sp, 1e-6)), 1), 1024))
    lw = float(np.float32(np.float32(na) / np.float32(n)))
    rough = float(params.get("rough", 0.0))
    reach = (float(params["meander"]) * (1.0 + 0.4 * rough) + 0.35 * lw
             + 0.5 * (1.35 + 0.6 * rough) * (1.0 + 0.5 * rough) * float(params["width"]) * max(float(params["halo"]), 1.0) + 1.5)
    nscan = int(min(max(math.ceil(reach / lw) + 1, 1), 96))
    return n, lw, nscan


def _smooth(f):
    return (f * f * (F32(3.0) - F32(2.0) * f)).astype(F32)


def vn1(s, k, tf, cells: int):
    """Smooth 1D value noise along tf with `cells` cells, own lattice per lane k."""
    x = (np.asarray(tf, F32) * F32(cells)).astype(F32)
    i = np.floor(x).astype(F32)
    f = (x - i).astype(F32)
    i0 = np.mod(i.astype(np.int64), cells).astype(np.uint32)
    i1 = np.mod(i.astype(np.int64) + 1, cells).astype(np.uint32)
    a = rng.u01(rng.hash2(s, k, i0))
    b = rng.u01(rng.hash2(s, k, i1))
    return (a + (b - a) * _smooth(f)).astype(F32)


def vn2(s, uf, tf, nu: int, nt: int):
    """Smooth 2D value noise on nu x nt cells (wraps on both)."""
    x = (np.asarray(uf, F32) * F32(nu)).astype(F32)
    y = (np.asarray(tf, F32) * F32(nt)).astype(F32)
    ix, iy = np.floor(x), np.floor(y)
    fx = _smooth((x - ix).astype(F32))
    fy = _smooth((y - iy).astype(F32))
    ix, iy = ix.astype(np.int64), iy.astype(np.int64)
    x0, x1 = np.mod(ix, nu).astype(np.uint32), np.mod(ix + 1, nu).astype(np.uint32)
    y0, y1 = np.mod(iy, nt).astype(np.uint32), np.mod(iy + 1, nt).astype(np.uint32)
    a = rng.u01(rng.hash2(s, x0, y0))
    b = rng.u01(rng.hash2(s, x1, y0))
    c = rng.u01(rng.hash2(s, x0, y1))
    d = rng.u01(rng.hash2(s, x1, y1))
    top = (a + (b - a) * fx).astype(F32)
    bot = (c + (d - c) * fx).astype(F32)
    return (top + (bot - top) * fy).astype(F32)


def lane_rand(s, i, k, e=0):
    """Random number i of lane k; e = 0: one for the lane, start_key(): one for each run it sends."""
    return rng.u01(rng.hash2(rng.hash_seed(s, i), k, e))


def start_key(s, k, tf, rough):
    """rough: which stretch of the lane (STRETCH per tile, shifted per lane) a run leaving at tf belongs to, from 1; 0 with rough=0."""
    if float(rough) <= 0.0:
        return np.uint32(0)
    return (np.floor((np.asarray(tf, F32) * F32(STRETCH) + lane_rand(s, 12, k)).astype(F32)).astype(np.int64) + 1).astype(np.uint32)


def centre(s, k, tf, n, lw, meander, rough=0.0):
    """Lane k's centre line across (texels) at tf."""
    k = np.asarray(k, np.uint32)
    jit = ((lane_rand(s, 2, k) - F32(0.5)) * F32(0.7)).astype(F32)
    uf = ((k.astype(F32) + F32(0.5)) / F32(n)).astype(F32)
    shared = vn2(rng.hash_seed(s, 6), uf, tf, max(n // 3, 1), 4)
    own = vn1(rng.hash_seed(s, 7), k, tf, 32)
    m = (F32(0.65) * (F32(2.0) * shared - F32(1.0))
         + F32(0.35) * (F32(2.0) * own - F32(1.0))).astype(F32)
    if float(rough) > 0.0:      # it steps round every bump of the wall
        m = (m + F32(rough) * F32(0.4) * (F32(2.0) * vn1(rng.hash_seed(s, 13), k, tf, 110) - F32(1.0))).astype(F32)
    base = (F32(lw) * ((k.astype(F32) + F32(0.5)) + jit)).astype(F32)
    return (base + F32(meander) * m).astype(F32)


def _img(direction, a, t, w, h):
    """(y, x) image indices for across a and along t (integer arrays)."""
    if direction == "down":
        return t, a
    if direction == "up":
        return (h - 1) - t, a
    if direction == "right":
        return a, t
    return a, (w - 1) - t


def _across_sample(img, direction, c, t, w, h, strip):
    """Bilinear read across at c (texels, continuous; texel centres at i + 0.5) on row t."""
    na = w if vertical(direction) else h
    x = (c - F32(0.5)).astype(F32)
    i0 = np.floor(x)
    fw = (x - i0).astype(F32)
    i0 = i0.astype(np.int64)

    def wrap_a(i):
        if vertical(direction) or not strip:
            return np.mod(i, na)
        return np.clip(i, 0, na - 1)

    def wrap_t(tt):
        nt = h if vertical(direction) else w
        if strip and vertical(direction):
            return np.clip(tt, 0, nt - 1)
        return np.mod(tt, nt)

    tt = wrap_t(np.asarray(t, np.int64))
    ya, xa = _img(direction, wrap_a(i0), tt, w, h)
    yb, xb = _img(direction, wrap_a(i0 + 1), tt, w, h)
    va = img[ya, xa].astype(F32)
    vb = img[yb, xb].astype(F32)
    return (va + (vb - va) * fw).astype(F32)


def start_cells(params, size) -> int:
    """start="along": cells along the flow per tile (one possible start per lane and cell, each
    about `length` long)."""
    w, h = size
    nt = h if vertical(params["direction"]) else w
    L = max(float(np.float32(params["length"])), 1.0)
    return int(min(max(round(nt / L), 1), nt))


def _cell_of(tm, shift, ncell, nt):
    """(cell index, rows from the cell's first row to tm, cell length) of along-row tm (0..nt-1)
    for a lane whose cells are shifted by `shift` rows (integers, as in the shader)."""
    tsh = (tm + shift) % nt
    c = (tsh * ncell) // nt
    st = (c * nt + ncell - 1) // ncell
    en = ((c + 1) * nt + ncell - 1) // ncell
    return c, tsh - st, en - st


def lane_shift(s, k, nt) -> int:
    """start="along": lane k's cells start this many rows later (so cells do not line up)."""
    return min(int(np.floor(F32(lane_rand(s, 9, np.uint32(k))) * F32(nt))), nt - 1)


def along_starts(ctx, src, params, strip=False):
    """start="along": for each lane, the set of absolute along rows (t0..nt-1) where a run starts.
    Each lane's along axis is cut into ``start_cells`` cells (shifted by a random number of rows
    per lane); a cell fires with chance (per lane and cell, not per lane) and its run starts on a
    random one of the cell's rows that lie inside the source (none inside: no run)."""
    w, h = ctx.size
    direction = params["direction"]
    n, lw, _ = lane_plan(params, ctx.size)
    nt = h if vertical(direction) else w
    ncell = start_cells(params, ctx.size)
    s = rng.hash_seed(ctx.seed, params["seed"])
    bounded = strip and vertical(direction)
    t0 = 0 if bounded else -nt
    chance = F32(params["chance"])
    # inside[t, k] for every row a cell can reach (wrapped reads, or clamped in a strip)
    lo, hi = t0 - nt, 2 * nt
    ks = np.arange(n, dtype=np.uint32)
    inside = {}
    for t in range(lo, hi):
        tm = t % nt
        tf = F32((F32(tm) + F32(0.5)) / F32(nt))
        c = centre(s, ks, np.full(n, tf, F32), n, lw, params["meander"], params.get("rough", 0.0))
        v = _across_sample(src, direction, c, np.full(n, t, np.int64), w, h, strip)
        inside[t] = v > F32(0.5)
    s10, s11 = rng.hash_seed(s, 10), rng.hash_seed(s, 11)
    out = []
    for k in range(n):
        shift = lane_shift(s, k, nt)
        starts = set()
        t = t0
        while t < nt:
            c, off, ln = _cell_of(t % nt, shift, ncell, nt)
            cs = t - off
            ins = [r for r in range(cs, cs + ln) if (not bounded or 0 <= r < nt) and inside[r][k]]
            fire = rng.u01(rng.hash2(s10, np.uint32(k), np.uint32(c))) < chance
            if ins and fire:
                u = F32(rng.u01(rng.hash2(s11, np.uint32(k), np.uint32(c))))
                j = min(int(np.floor(F32(u * F32(len(ins))))), len(ins) - 1)
                starts.add(ins[j])
            t = cs + ln
        out.append(starts)
    return out


def rough_starts(ctx, src, params, strip=False):
    """rough, from edges: (live, dist), both (Nt, n). live: this row is the last one of a source and sends a run. dist: rows from
    here to the next live row below (huge: none): a run ends there instead of being cut off."""
    w, h = ctx.size
    direction = params["direction"]
    n, lw, _ = lane_plan(params, ctx.size)
    nt = h if vertical(direction) else w
    s, k, rough = rng.hash_seed(ctx.seed, params["seed"]), np.arange(n, dtype=np.uint32), params["rough"]
    wet, fires = np.zeros((nt, n), bool), np.zeros((nt, n), bool)
    for t in range(nt):
        tf = F32((F32(t) + F32(0.5)) / F32(nt))
        c = centre(s, k, np.full(n, tf, F32), n, lw, params["meander"], rough)
        wet[t] = _across_sample(src, direction, c, np.full(n, t, np.int64), w, h, strip) > F32(0.5)
        fires[t] = lane_rand(s, 1, k, start_key(s, k, tf, rough)) < F32(params["chance"])
    bounded = strip and vertical(direction)
    live = wet & fires & ~np.concatenate([wet[1:], wet[-1:] if bounded else wet[:1]])
    dist, d = np.zeros((nt, n)), np.full(n, 1e9)
    for t in range(nt - 1 if bounded else 2 * nt - 1, -1, -1):
        if t < nt:
            dist[t] = d
        d = np.where(live[t % nt], 1, d + 1)
    return live, dist


def walk(ctx, src, length_by, params, strip=False):
    """Pass 1: the (D, Lr) table, shape (Nt, n, 2)."""
    w, h = ctx.size
    direction = params["direction"]
    n, lw, _ = lane_plan(params, ctx.size)
    nt = h if vertical(direction) else w
    s = rng.hash_seed(ctx.seed, params["seed"])
    k = np.arange(n, dtype=np.uint32)
    along_mode = params.get("start", "edge") == "along"
    if along_mode:
        starts = along_starts(ctx, src, params, strip=strip)
    var = F32(params["variation"])
    length = F32(params["length"])
    rough = params.get("rough", 0.0)
    t0 = 0 if (strip and vertical(direction)) else -nt
    ahead = rough_starts(ctx, src, params, strip) if float(rough) > 0.0 and not along_mode else None
    te = np.full(n, -1, np.int64)
    have = np.zeros(n, bool)
    lr = np.zeros(n, F32)
    table = np.zeros((nt, n, 2), F32)
    table[..., 0] = -1.0
    for t in range(t0, nt):
        tm = t % nt
        tf = F32((F32(tm) + F32(0.5)) / F32(nt))
        c = centre(s, k, np.full(n, tf, F32), n, lw, params["meander"], rough)
        v = _across_sample(src, direction, c, np.full(n, t, np.int64), w, h, strip)
        e = start_key(s, k, tf, rough)
        alive = along_mode | (lane_rand(s, 1, k, e) < F32(params["chance"]))
        wet = v > F32(0.5)
        ins = alive & wet if ahead is None else ahead[0][tm]
        # a run starts on the first row below the source: its length from the exit row
        lv = np.clip((lane_rand(s, 5, k, e) + F32(0.6) * (vn1(rng.hash_seed(s, 5), k, np.full(n, tf, F32), 3)
                                                       - F32(0.5))).astype(F32), F32(0.0), F32(1.0))
        lf = (F32(1.0) - F32(0.85) * var * lv).astype(F32)
        if length_by is not None:
            lb = np.clip(_across_sample(length_by, direction, c, np.full(n, t, np.int64), w, h,
                                        strip), F32(0.0), F32(1.0)).astype(F32)
        else:
            lb = np.ones(n, F32)
        lnew = np.maximum((length * lf * lb).astype(F32), F32(1.0)).astype(F32)
        if ahead is not None:
            lnew = np.minimum(lnew, ahead[1][tm]).astype(F32)
        if along_mode:
            st = np.array([t in starts[i] for i in range(n)], bool)
            te = np.where(st, t, te)
            lr = np.where(st, lnew, lr).astype(F32)
            have = have | st
            D = (t - te).astype(F32)
            run = have & (D <= lr)
            if t >= 0:
                table[t, :, 0] = np.where(run, D, F32(-1.0))
                table[t, :, 1] = np.where(run, lr, F32(0.0))
            continue
        te = np.where(ins, t, te)
        lr = np.where(ins, lnew, lr).astype(F32)
        have = have | ins
        D = (t - te).astype(F32)
        run = have & (D <= lr)
        out_d = np.where(ins, F32(0.0), np.where(run, D, F32(-1.0))).astype(F32)
        if t >= 0:
            table[t, :, 0] = out_d
            table[t, :, 1] = np.where(run | ins, lr, F32(0.0))
    return table


def draw(ctx, table, params):
    """Pass 2: (out, halo, along, id)."""
    w, h = ctx.size
    direction = params["direction"]
    n, lw, nscan = lane_plan(params, ctx.size)
    vert = vertical(direction)
    na, nt = (w, h) if vert else (h, w)
    s = rng.hash_seed(ctx.seed, params["seed"])
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    if direction == "down":
        a, t = xx, yy
    elif direction == "up":
        a, t = xx, (h - 1) - yy
    elif direction == "right":
        a, t = yy, xx
    else:
        a, t = yy, (w - 1) - xx
    ac = (a.astype(F32) + F32(0.5)).astype(F32)
    tf = ((t.astype(F32) + F32(0.5)) / F32(nt)).astype(F32)
    kc = np.floor((ac / F32(lw)).astype(F32)).astype(np.int64)
    var = F32(params["variation"])
    width = F32(params["width"])
    taper = F32(params["taper"])
    fo = F32(params["falloff"])
    halo = F32(params["halo"])
    fin = np.maximum(F32(params["fade_in"]), F32(1e-4)).astype(F32)
    rough = F32(params.get("rough", 0.0))
    if rough > 0:       # one noise per texel, drawn out along the flow, for the edges of all runs
        fa = int(np.clip(np.floor(F32(na) / width * F32(0.7) + F32(0.5)), 4, 512))
        f = (fa, max(fa // 4, 2)) if vert else (max(fa // 4, 2), fa)
        U, V = ((xx.astype(F32) + F32(0.5)) / F32(w)).astype(F32), ((yy.astype(F32) + F32(0.5)) / F32(h)).astype(F32)
        fray = (rough * F32(2.2) * fractal.noise(rng.hash_seed(s, 17), U, V, f, F32(w), 4, 0.7)).astype(F32)
    acc = np.ones((h, w), F32)
    acch = np.ones((h, w), F32)
    best = np.zeros((h, w), F32)
    along = np.zeros((h, w), F32)
    ids = np.zeros((h, w), np.uint32)
    for j in range(-nscan, nscan + 1):
        k = np.mod(kc + j, n).astype(np.uint32)
        D = table[t, k, 0]
        Lr = table[t, k, 1]
        ok = D >= F32(1.0)
        te = np.mod(t - np.maximum(D, F32(0.0)).astype(np.int64), nt)
        e = start_key(s, k, ((te.astype(F32) + F32(0.5)) / F32(nt)).astype(F32), rough)
        c = centre(s, k, tf, n, lw, params["meander"], rough)
        d = (ac - c).astype(F32)
        d = (d - F32(na) * np.floor((d / F32(na) + F32(0.5)).astype(F32))).astype(F32)
        ad = np.abs(d).astype(F32)
        sr = (D / np.maximum(Lr, F32(1.0))).astype(F32)
        sr = np.clip(sr, F32(0.0), F32(1.0)).astype(F32)
        g = _smooth(np.clip((sr / fin).astype(F32), F32(0.0), F32(1.0)).astype(F32))
        wf = (F32(1.0) - F32(0.6) * var * lane_rand(s, 3, k, e)).astype(F32)
        sf = (F32(1.0) - F32(0.7) * var * lane_rand(s, 4, k, e)).astype(F32)
        wob = (F32(1.0) + F32(0.35) * var * (F32(2.0) * vn1(rng.hash_seed(s, 8), k, tf, 24) - F32(1.0))).astype(F32)
        if rough > 0:   # beads and narrow places
            wob = (wob + rough * (F32(0.24) * (F32(2.0) * vn1(rng.hash_seed(s, 14), k, tf, 70) - F32(1.0))
                                  + F32(0.12) * (F32(2.0) * vn1(rng.hash_seed(s, 15), k, tf, 230) - F32(1.0)))).astype(F32)
        wid = (width * wf * wob * (F32(0.3) + F32(0.7) * g) * (F32(1.0) - taper * sr)).astype(F32)
        hw = (F32(0.5) * wid).astype(F32)
        hwe = np.maximum(hw, F32(0.75)).astype(F32)
        if fo == F32(0.0):
            fade = np.ones_like(sr)
        else:
            b = (F32(1.0) - sr).astype(F32)
            with np.errstate(divide="ignore"):
                fade = np.where(b > 0, np.power(np.maximum(b, F32(1e-30)), fo), F32(0.0)).astype(F32)
        st = (sf * fade * (F32(0.25) + F32(0.75) * g)).astype(F32)
        if rough > 0:   # dried in patches; frayed sides
            st = np.minimum((st * (F32(1.0) + rough * (F32(0.45) - F32(0.9) * vn1(rng.hash_seed(s, 16), k, tf, 48)))).astype(F32), F32(1.0)).astype(F32)
            st = (st * _smooth(np.minimum((Lr / (F32(2.0) * width)).astype(F32), F32(1.0)))).astype(F32)     # no runs shorter than they are wide
            ad = np.maximum((ad + hwe * fray).astype(F32), F32(0.0)).astype(F32)
        q = np.clip(((hwe - ad) / (F32(0.6) * hwe)).astype(F32), F32(0.0), F32(1.0)).astype(F32)
        v = (st * (hw / hwe) * _smooth(q)).astype(F32)
        hh = np.maximum((hw * halo).astype(F32), F32(1.0)).astype(F32)
        if rough > 0:
            ad = (np.abs(d) + F32(0.6) * hh * fray).astype(F32)
        qh = np.clip(((hh - ad) / (F32(0.6) * hh)).astype(F32), F32(0.0), F32(1.0)).astype(F32)
        vh = (st * _smooth(qh)).astype(F32)
        v = np.where(ok, v, F32(0.0)).astype(F32)
        vh = np.where(ok, vh, F32(0.0)).astype(F32)
        acc = (acc * (F32(1.0) - v)).astype(F32)
        acch = (acch * (F32(1.0) - vh)).astype(F32)
        up = v > best
        best = np.where(up, v, best).astype(F32)
        along = np.where(up, sr, along).astype(F32)
        ids = np.where(up, k + np.uint32(1), ids).astype(np.uint32)
    out = (F32(1.0) - acc).astype(F32)
    hal = (F32(1.0) - acch).astype(F32)
    return out, hal, along, ids


def trickle(ctx, inputs, params, strip=False):
    src = np.asarray(inputs["source"], F32)
    lb = inputs.get("length_by")
    if lb is not None:
        lb = np.asarray(lb, F32)
    table = walk(ctx, src, lb, params, strip=strip)
    out, hal, along, ids = draw(ctx, table, params)
    return {"out": out, "halo": hal, "along": along, "id": ids}
