"""numpy reference for masonry (patina/tex/wgsl/pattern/masonry_*.wgsl): brick and stone walls that were laid by hand
and have aged.

Two separate surfaces, units and mortar. Only their heights decide which one shows. Heights are worked out in c, a
length that follows from the size of the units and the joints (``unit_length``; 1 cm for bricks 10 cm high with
15 mm joints) and leave the node as 0.8 + h / 5. Measured against an 8K scan of a rough brick wall.

1. lay: where the units are and how they were cut. ``coursed``: courses and joints as in ashlar (borders moved by
   course_var and length_var), but every unit sits in its own way: each side moves in by its own amount and the whole
   unit is turned a little (``uneven``), so joints are never ruled lines although every edge is straight; no warp,
   which would make rubber; courses sag a little over several units, but each unit stays stiff. A brick's edge is a straight line with fine grit and a few
   single chips, never wavy all along. ``rubble``: field stones, the cells of a
   power diagram (sites jittered on a staggered lattice, each with its own weight, so big and small stones), corners
   rounded by a smooth minimum, outlines made lumpy by pushing the layout about, faces domed; a second, finer layer
   behind them puts small stones into the gaps, as a waller does. The outline of a stone is torn: rounded bites with points left
   between them, and chips. Faces stay flat: broad dips, flakes off the arris, a skin that came off in patches (a soft
   or a crisp step), frost flakes on a few units; no noise contour is ever cut in as a crack.
2. exposure: the edges are worn, not drawn. How fast a spot wears = how soft it is (each unit its own, in blotches)
   times how far it stands above its surroundings, at two small sizes, repeated. An arris wears round where the
   brick is soft and stays sharp where it is hard, as in spheroidal weathering.
3. face: blisters (burnt dark in the kiln; round and raised), pits, shallow dents, grain and hairline cracks. They come in
   clusters, many on some units and few on most; some units are torn all over, some show drag lines, some are smooth.
4. bed: the mortar is a rough surface that follows the wall around it (blurred over the units only, so the joints do not
   pull it down) at the level ``mortar``. Seen from the side it is a U: level with each unit where it meets it, lowest in
   the middle of the joint. It thins out at once on a face; a few units are smeared over where the trowel slipped.
   A unit that sits deeper than its neighbours is covered, a proud one stands clear. Patches of the trowelled skin
   weathered off down to packed sand grains and small stones, and in stretches the mortar crumbled away beside a unit: a
   ledge there, at worst a narrow gap. These gaps are what draws the thin dark lines round some units, by real depth.

units, mortar: the two surfaces; height = the higher of the two with the bank between them. gap = where the mortar shows.
damage = what wear, chips and frost took off the units, and where the mortar lost its skin. pits = holes, blisters and cracks
on the units. film = dirt and lime on the faces: a rim round every unit, clear-cut patches, a few units all under it. tone =
0..1 for the colour ramp: the unit's own shade, a drift over neighbouring units and blotches inside the unit. id, uv as in
tiles. Lengths (gap, rounding) arrive in texels. Noise is hashed from the unit's id, so nothing runs on over a joint.
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.blur import blur_field
from patina.tex.reference.detail import bumps, hairline, flakes, holes
from patina.tex.reference.jfa import jfa_seeds, seed_d2
from patina.tex.reference.spatial import roll_get
from patina.tex.reference.fractal import noise as _noise, smooth as _smooth
from patina.tex.reference.planks import _find_slot

F32 = np.float32
U32 = np.uint32
STYLES = ("coursed", "rubble")
ALIGN_ORIGIN = {"center": 0.5, "edge": 0.0}


ROUNDS = 5
BANK = F32(0.15)
CRACK = F32(0.045)
# radius in c, strength per round
EXPOSURE_STEPS = ((0.4, 0.08), (0.15, 0.30))
BED_RADII = (6.0, 1.0)


def unit_length(p, size) -> float:
    """c in texels: between the size of the units and the width of the joints."""
    w, h = size
    small = 0.5 * min(w / p["count"][0], h / p["count"][1])
    return 0.365 * math.sqrt(small * min(max(float(p["gap"]), 0.1 * small), 0.6 * small))


def cells(p, size) -> int:
    """Noise cells per tile for the blotches (15 c); every other size is a multiple of this."""
    return int(min(max(round(size[0] / (15.4 * unit_length(p, size))), 2), 64))


def _coursed(p, s, U, V0, W, H):
    # courses rise and sag a little over a few units. The units are stiff: each lies as high as the course does in its middle, and none is bent
    def sagging(u, v):
        return (F32(0.32) * F32(p["uneven"]) / F32(p["count"][1]) * _noise(rng.hash_seed(s, 9), u, v, (4, 3), W, 2, 0.5)).astype(F32)

    sag = sagging(U, V0)
    V = (V0 + sag).astype(F32)
    cx, cy = (int(v) for v in p["count"])
    one, half = F32(1), F32(0.5)
    org = F32(ALIGN_ORIGIN[p["align"]])
    y = (V * F32(cy) - org + half).astype(F32)
    j, lo, hi, span = _find_slot(y, cy, rng.hash_seed(s, 1), U32(0), F32(p["course_var"]))
    sh = F32(H / F32(cy))
    shift = (org - half + F32(p["row_offset"]) * ((j & 1).astype(F32) - half)).astype(F32)
    x = (U * F32(cx) - shift).astype(F32)
    i, lx, hx, sx = _find_slot(x, cx, rng.hash_seed(s, 2), j.astype(U32), F32(p["length_var"]))
    sw = F32(W / F32(cx))
    ident = (U32(1) + j.astype(U32) * U32(cx) + i.astype(U32)).astype(U32)
    # texels from the unit's middle, and its half size
    ax, ay = (half * (lx - hx) * sw).astype(F32), (half * (lo - hi) * sh).astype(F32)
    mu, mv = (U - ax / W).astype(F32), (V0 - ay / H).astype(F32)
    ay = (ay + (sagging(mu - np.floor(mu), mv - np.floor(mv)) - sag) * H).astype(F32)
    bx, by = (half * sx * sw).astype(F32), (half * span * sh).astype(F32)
    k = rng.hash_seed(s, 3)
    un = F32(p["uneven"])

    def r(c):
        return rng.u01(rng.hash2(k, ident, c))

    lim = (np.minimum(by, bx) * F32(0.22) * un).astype(F32)
    l, rr, t, b = ((lim * r(c) * r(c + 8)).astype(F32) for c in range(4))
    ang = ((r(4) - half) * F32(0.11) * un * np.minimum(one, F32(2.2) * by / bx)).astype(F32)
    ox, oy = (ax - half * (l - rr)).astype(F32), (ay - half * (t - b)).astype(F32)
    qx, qy = (ox + ang * oy).astype(F32), (oy - ang * ox).astype(F32)
    ex, ey = (bx - half * (l + rr)).astype(F32), (by - half * (t + b)).astype(F32)
    # every corner broken its own way: most a little, a few a lot
    c = (U32(20) + (qx > 0).astype(U32) + U32(2) * (qy > 0).astype(U32)).astype(U32)
    small = np.minimum(ex, ey)
    rad = np.minimum(half * F32(p["gap"]) + F32(p["rounding"]) * (half + r(c)) + small * F32(0.85) * F32(p["wear"]) * r(c + 4) ** 5, small * F32(0.9)).astype(F32)
    dx, dy = (np.abs(qx) - (ex - rad)).astype(F32), (np.abs(qy) - (ey - rad)).astype(F32)
    out = np.sqrt(np.maximum(dx, 0) ** 2 + np.maximum(dy, 0) ** 2)
    d = (rad - out - np.minimum(np.maximum(dx, dy), 0)).astype(F32)
    uv = np.stack([lx / sx, lo / span], -1).astype(F32)
    return ident, d, small.astype(F32), (qx / bx).astype(F32), (qy / by).astype(F32), uv


def box_steps(n: int) -> list[int]:
    """Flooding steps that carry a piece's reach to all of its texels: down through the powers of two, twice. They start at a
    quarter of the tile: half a tile to the left and half a tile to the right are the same texel."""
    down = [s for s in (1 << k for k in range(14, -1, -1)) if s <= max(n // 4, 1)]
    return down + down


def given(p, s, ident, W, H):
    """Pieces that another node laid out: d = distance to the nearest border, the rest from the box round each piece, whose corners
    break off as those of a brick do."""
    ident = np.asarray(ident, U32)
    edge = np.zeros(ident.shape, bool)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        edge |= roll_get(ident, dy, dx) != ident
    d2, ok = seed_d2(*jfa_seeds(edge.astype(F32), "on"))
    d = np.where(ok, np.sqrt(d2.astype(F32)) + F32(0.5), W).astype(F32)
    top = np.array([W, H, W, H], F32)
    box = np.zeros(ident.shape + (4,), F32)
    for step in box_steps(int(max(W, H))):
        new = box
        for dy in (-step, 0, step):
            for dx in (-step, 0, step):
                if dx or dy:
                    same = roll_get(ident, dy, dx) == ident
                    new = np.where(same[..., None], np.maximum(new, roll_get(box, dy, dx) + np.array([-dx, -dy, dx, dy], F32)), new)
        box = np.minimum(new, top).astype(F32)
    size = box[..., :2] + box[..., 2:] + F32(1)
    b, a = F32(0.5) * size, F32(0.5) * (box[..., :2] - box[..., 2:])
    k = rng.hash_seed(s, 3)
    # set by hand like a brick of coursed(): a little short on some sides, a little askew
    un = F32(p["uneven"])
    u = lambda n: rng.u01(rng.hash2(k, ident, U32(n) if np.isscalar(n) else n))                 # noqa: E731
    lim = (b.min(-1) * F32(0.22) * un).astype(F32)
    lo = (lim[..., None] * np.stack([u(0) * u(8), u(2) * u(10)], -1)).astype(F32)
    hi = (lim[..., None] * np.stack([u(1) * u(9), u(3) * u(11)], -1)).astype(F32)
    ang = ((u(4) - F32(0.5)) * F32(0.11) * un * np.minimum(F32(1), F32(2.2) * b[..., 1] / b[..., 0])).astype(F32)
    o = (a - F32(0.5) * (lo - hi)).astype(F32)
    t = np.stack([o[..., 0] + ang * o[..., 1], o[..., 1] - ang * o[..., 0]], -1).astype(F32)
    half = (b - F32(0.5) * (lo + hi)).astype(F32)
    c = (U32(20) + (t[..., 0] > 0).astype(U32) + U32(2) * (t[..., 1] > 0).astype(U32)).astype(U32)
    small = half.min(-1)
    r = F32(0.5) * F32(p["gap"]) + F32(p["rounding"]) * (F32(0.5) + u(c)) + small * F32(0.85) * F32(p["wear"]) * u(c + U32(4)) ** 5
    rad = np.minimum(r, small * F32(0.9)).astype(F32)
    e = (np.abs(t) - (half - rad[..., None])).astype(F32)
    out = np.sqrt((np.maximum(e, 0) ** 2).sum(-1))
    inner = np.minimum(d, rad - out - np.minimum(e.max(-1), 0)).astype(F32)
    no = ident == 0
    q = np.where(no[..., None], F32(0), t / b).astype(F32)
    uv = np.where(no[..., None], F32(0), (box[..., :2] + F32(0.5)) / size).astype(F32)
    return ident, np.where(no, -d, inner).astype(F32), np.where(no, F32(1), small).astype(F32), q[..., 0], q[..., 1], uv


def _stones(k, U, V, W, H, count, rounding, length_var, uneven, round_):
    """One layer of field stones: the cells of a power diagram with rounded corners."""
    cx, cy = count
    sw, sh = F32(W / F32(cx)), F32(H / F32(cy))
    X, Y = (U * F32(cx)).astype(F32), (V * F32(cy)).astype(F32)
    IX, IY = np.floor(X).astype(np.int64), np.floor(Y).astype(np.int64)
    fx, fy = (X - IX).astype(F32), (Y - IY).astype(F32)
    jit = F32(0.62) + F32(0.3) * uneven

    def site(gx, gy):
        wx, wy = np.mod(IX + gx, cx).astype(U32), np.mod(IY + gy, cy).astype(U32)
        h = rng.hash2(k, wx, wy)
        stag = F32(0.5) * (np.mod(IY + gy, 2) if cy % 2 == 0 else 0 * IY).astype(F32)
        px = F32(gx) + stag + F32(0.25) + (rng.u01(rng.hash2(h, U32(0), U32(0))) - F32(0.5)) * jit - fx
        py = F32(gy) + F32(0.5) + (rng.u01(rng.hash2(h, U32(1), U32(0))) - F32(0.5)) * jit - fy
        w = length_var * F32(0.55) * (rng.u01(rng.hash2(h, U32(2), U32(0))) - F32(0.35))
        return px.astype(F32), py.astype(F32), w.astype(F32), (U32(1) + wy * U32(cx) + wx).astype(U32)

    best = None
    sites = [site(gx, gy) for gy in range(-2, 3) for gx in range(-2, 3)]
    for px, py, w, n in sites:
        m = (px * px + py * py - w).astype(F32)
        if best is None:
            best = [m, px, py, n]
        else:
            t = m < best[0]
            best = [np.where(t, a, b) for a, b in zip((m, px, py, n), best)]
    m0, x0, y0, ident = best
    small = F32(0.42) * np.minimum(sw, sh)
    kr = (rounding + small * F32(round_)).astype(F32)
    d = np.full(U.shape, F32(1e6), F32)
    for px, py, w, n in sites:
        ex, ey = (px - x0).astype(F32), (py - y0).astype(F32)
        other = (ex * ex + ey * ey) > F32(1e-6)
        num = F32(0.5) * ((px * px + py * py - w) - m0)
        e = num / np.maximum(np.sqrt((ex / sw) ** 2 + (ey / sh) ** 2), F32(1e-6))
        e = np.where(other, e, F32(1e6)).astype(F32)
        h = np.clip(F32(0.5) + F32(0.5) * (d - e) / kr, 0, 1).astype(F32)      # smooth minimum: rounded corners
        d = np.where(other, (d + (e - d) * h - kr * h * (F32(1) - h)), d).astype(F32)
    d = (d + F32(0.16) * kr).astype(F32)              # the smooth minimum pulls straight edges in a little too
    qx, qy = np.clip(-x0 * F32(1.6), -1, 1).astype(F32), np.clip(-y0 * F32(1.6), -1, 1).astype(F32)
    return ident.astype(U32), d, small, qx, qy


def _rubble(p, s, U, V, W, H, f_unit):
    count = tuple(int(v) for v in p["count"])
    k, un, gap = rng.hash_seed(s, 4), F32(p["uneven"]), F32(p["gap"])
    amp = (F32(0.15) + F32(0.30) * un) / F32(max(count))
    X = (U + _noise(rng.hash_seed(s, 10), U, V, f_unit, W, 2, 0.4) * amp).astype(F32)
    Y = (V + _noise(rng.hash_seed(s, 11), U, V, f_unit, W, 2, 0.4) * amp).astype(F32)
    rest = (F32(p["rounding"]), F32(p["length_var"]), un)
    ia, da, sa, ax, ay = _stones(k, X, Y, W, H, count, *rest, 0.55)
    ib, db, sb, bx, by = _stones(rng.hash_seed(s, 12), X, Y, W, H, tuple(c * 5 // 2 for c in count), *rest, 0.3)
    db = np.minimum(db, -da + F32(0.2) * gap).astype(F32)                # behind the big ones
    back = (da <= F32(0.5) * gap) & ~(db - F32(0.5) * gap < da - F32(0.5) * gap)
    ident = np.where(back, ib + U32(count[0] * count[1]), ia).astype(U32)
    qx, qy = np.where(back, bx, ax).astype(F32), np.where(back, by, ay).astype(F32)
    uv = np.stack([F32(0.5) + F32(0.5) * qx, F32(0.5) + F32(0.5) * qy], -1).astype(F32)
    return ident, np.where(back, db, da).astype(F32), np.where(back, sb, sa).astype(F32), qx, qy, uv, back.astype(F32)


def masonry(ctx, inputs, p):
    w, h = ctx.size
    W, H = F32(w), F32(h)
    one, half, zero = F32(1), F32(0.5), F32(0)
    s = rng.hash_seed(ctx.seed, p["seed"])
    U, V = np.meshgrid(((np.arange(w, dtype=F32) + half) / W).astype(F32), ((np.arange(h, dtype=F32) + half) / H).astype(F32))
    c, f = F32(unit_length(p, ctx.size)), cells(p, ctx.size)
    wear, un, gap = F32(p["wear"]), F32(p["uneven"]), F32(p["gap"])
    rubble = p["style"] == "rubble"
    # ---- 1 lay
    pieces = (inputs or {}).get("id")
    if pieces is not None:
        ident, d, small, qx, qy, uv = given(p, s, pieces, W, H)
        back = zero
    elif rubble:
        ident, d, small, qx, qy, uv, back = _rubble(p, s, U, V, W, H, max(f, 4))
    else:
        ident, d, small, qx, qy, uv = _coursed(p, s, U, V, W, H)
        back = zero
    key = rng.hash_seed(rng.hash_seed(s, 5), ident)

    def r(k):
        return rng.u01(rng.hash2(key, U32(k), U32(77)))

    def own(k, mul, octaves, gain):                             # noise of this unit alone
        return _noise(rng.hash_seed(key, k), U, V, int(f * mul), W, octaves, gain)

    def wall(k, freq, octaves, gain):                           # noise that runs over the whole wall
        return _noise(rng.hash_seed(rng.hash_seed(s, 6), k), U, V, freq, W, octaves, gain)

    age = F32(1.65) * wear
    dense = r(14) * r(14)                                       # 0 = hard and closed, 1 = soft and open
    along = _smooth(-0.10, 0.25, own(42, 2, 2, 0.55))           # stretches of the edge that crumbled
    chip = np.maximum(own(43, 3, 4, 0.55) + F32(0.34) * (flakes(rng.hash_seed(key, 56), U, V, f * 9, 1.0, W) - half) - (F32(0.42) - F32(0.30) * wear - F32(0.16) * r(18) * r(18)), zero)
    bulge = own(40, 1, 2, 0.55) * (F32(0.10) + F32(0.25) * un if rubble else F32(0.05))
    # torn, not wavy: angular pieces broken out, a few large and many small, and crumbs between them
    bites = np.abs(own(53, 5, 5, 0.55))
    gone = flakes(rng.hash_seed(key, 54), U, V, f * 6, 7.0, W)
    e = (d - half * gap) / c + bulge
    if rubble:
        e = (e + (F32(0.06) + F32(0.16) * age) * own(41, 6, 8, 0.7) - (F32(0.05) + (F32(0.22) + F32(0.55) * along) * age) * bites
             - F32(0.4) * (F32(3) * chip + age * (F32(0.35) + F32(1.1) * r(36)) * (F32(2) * gone + F32(0.40) * flakes(rng.hash_seed(key, 55), U, V, f * 13, 3.0, W)))).astype(F32)
    else:
        # a brick was pressed or cut: its edge is a straight line with the grit of the clay in it. What is missing broke off in single
        # places, with whole edge between them; only a ruin crumbles all along
        ruin = _smooth(0.5, 1.0, wear)
        place = own(57, 2, 2, 0.5) + F32(0.16) * r(36) - F32(0.42) + F32(0.30) * wear
        single = _smooth(0.0, 0.05, place) * (F32(0.35) + F32(1.1) * r(37))
        e = (e + (F32(0.10) + F32(0.10) * age) * own(41, 24, 5, 0.65) - single * (F32(0.45) + F32(1.6) * bites + F32(2.2) * own(58, 5, 6, 0.6))
             - ruin * (F32(0.35) * along * bites + chip + F32(0.8) * gone)).astype(F32)
    mott = own(3, 1, 5, 0.6)
    spall = _smooth(0.0, 0.08, own(44, 1, 6, 0.52) * F32(1.3) + mott * half + (qx * (r(5) - half) + qy * (r(6) - half)) * F32(1.1)
                    - (F32(0.55) - F32(0.65) * wear * r(7))) * (r(8) < F32(0.03) + F32(0.17) * wear)
    var = F32(p["height_var"]) / F32(0.3)
    # the fired or dressed skin comes off in patches with a crisp border; the core below is lower and rough. On some
    # units it is all there, on some all gone; it goes first along the edges. The border is a soft step or a crisp one
    bare = _smooth(0.0, F32(0.03) + F32(0.15) * r(31), own(60, 1, 6, 0.55) + age * F32(0.36) * r(24) * r(24) - F32(0.30)
                   + F32(0.25) * wear * np.exp(-np.maximum(e, zero)))
    face = (var * (F32(-0.28) * r(9) - F32(0.32) * (r(19) < F32(0.16)) * (half + r(20))) - bare * (F32(0.05) + F32(0.12) * r(25))
            + un * F32(0.22) * ((r(10) - half) * qx + (r(11) - half) * qy) + F32(0.14) * mott
            - spall * (F32(0.12) + F32(0.30) * r(12) + F32(1.3) * own(49, 2, 4, 0.6)) - back).astype(F32)
    if (inputs or {}).get("back") is not None:
        face = (face - F32(5) * np.asarray(inputs["back"], F32)).astype(F32)
    if rubble:                                                  # field stones: a dome
        t = one - np.clip(e * c / (F32(0.75) * small * (F32(0.7) + F32(0.6) * r(17))), zero, one)
        face = (face - F32(0.32) * small / c * t * t * t).astype(F32)
    # broad gentle dips, and flakes off the arris: thin at their inner rim, deeper towards the edge
    dip = np.maximum(own(45, 2, 3, 0.5) - F32(0.02), zero) * (F32(0.4) + wear) * (F32(0.4) + F32(1.2) * r(22))
    a1 = (own(46, 3, 5, 0.5) + F32(0.72) * wear * r(23) - F32(0.25) - F32(0.28) * np.maximum(e, zero)).astype(F32)
    flaked = _smooth(0.0, 0.08, a1)
    face = (face - F32(1.1) * dip - flaked * (F32(0.05) + np.minimum(F32(1.1) * np.maximum(a1, zero), F32(0.45)))).astype(F32)
    # the arris is never a knife edge: rubbed round in some stretches, still quite sharp in others
    face = (face - (F32(0.05) + F32(0.14) * along) * (one - _smooth(0.0, F32(0.08) + F32(0.27) * along, e))).astype(F32)
    cut = np.where(e > 0, face, face - F32(1.8)).astype(F32)
    broken = np.clip(chip * F32(14) + F32(1.5) * age * gone, 0, 1) * (one - np.clip(e, 0, one))
    soft = ((F32(0.15) + along) * np.clip(F32(0.12) + age * (F32(0.5) * dense + F32(1.6) * own(50, 2, 3, 0.6) + F32(0.7) * own(51, 4, 4, 0.7)), 0, 3)).astype(F32)
    # ---- 2 exposure
    hu = cut
    for _ in range(ROUNDS):
        for radius, k in EXPOSURE_STEPS:
            hu = (hu - F32(k) * soft * np.maximum(hu - blur_field(hu, radius * float(c)), zero)).astype(F32)
    # ---- 3 face: every size of grain down to the texel, holes, hairline cracks; the rim is crumbly
    many = np.clip((F32(0.25) + F32(0.45) * wear) * dense + half * np.maximum(mott, zero), 0, 1).astype(F32)
    rough = np.clip(F32(0.30) + F32(1.25) * dense + F32(1.5) * mott, F32(0.2), F32(1.6)).astype(F32)
    rough = (rough * (F32(0.55) + F32(0.95) * np.maximum(np.maximum(broken, flaked), np.maximum(spall, bare))) + F32(1.5) * age * along * np.exp(-np.maximum(e, zero) * F32(2.5))).astype(F32)
    d1, m1 = holes(rng.hash_seed(key, 20), U, V, f * 12, F32(0.13) * many, W)
    d2, m2 = holes(rng.hash_seed(key, 21), U, V, f * 45, F32(0.35) * many, W)
    crack = hairline(rng.hash_seed(key, 22), U, V, f, (F32(0.25) + F32(0.75) * wear) * r(21) * r(21), CRACK * c, W)
    # no two units have the same surface: some are pocked all over, some torn, some show drag lines, some are nearly smooth
    # blisters burnt dark in the kiln and round pits, in clusters
    part = _smooth(-0.06, 0.14, own(52, 3, 4, 0.55) + F32(0.24) * (r(27) - half))
    spotted, pocked = (F32(0.25) if rubble else one) * (F32(0.06) + F32(0.94) * r(26) * r(26)) * part, _smooth(0.70, 0.90, r(33)) * part
    torn = _smooth(0.62, 0.95, r(28)) * part
    dragged = zero if rubble else _smooth(0.60, 0.90, r(29))
    plain = one - F32(0.65) * _smooth(0.65, 0.75, r(30))
    d3, m3 = holes(rng.hash_seed(key, 23), U, V, f * 13, F32(0.70) * pocked, W)
    d4, m4 = bumps(rng.hash_seed(key, 24), U, V, f * 11, F32(0.85) * spotted, W)
    d5, m5 = bumps(rng.hash_seed(key, 25), U, V, f * 28, F32(0.75) * spotted, W)
    d6, m6 = holes(rng.hash_seed(key, 26), U, V, f * 5, F32(0.30) * age * r(32), W)     # shallow dents
    hu = (hu - F32(6.5) * (d1 * m1 / F32(12) + d2 / F32(45)) - F32(0.12) * crack - F32(0.60) * d3 * m3
          + F32(0.60) * d4 + F32(0.28) * d5 - F32(0.35) * d6 * m6 * m6 * (F32(3) - F32(2) * m6)
          + F32(0.12) * rough * plain * own(30, 22, 7, 0.68) + F32(0.75) * torn * np.abs(own(31, 6, 7, 0.62))
          + F32(0.07) * dragged * _noise(rng.hash_seed(key, 32), U, V, (max(f // 2, 1), f * 12), W, 4, 0.7)).astype(F32)
    holed, burnt = np.maximum(np.maximum(m1, m2), np.maximum(m3, crack)), np.maximum(m4, m5)
    holed, burnt = np.where(burnt > holed, zero, holed), np.where(burnt > holed, burnt, zero)
    # ---- 4 bed
    on = (e > 0).astype(F32)
    (wh, wo), (nh, no) = ((blur_field((hu * on).astype(F32), rad * float(c)), blur_field(on, rad * float(c))) for rad in BED_RADII)
    far = (wh / np.maximum(wo, F32(0.05))).astype(F32)          # the wall round about: a unit that lies back is below it
    near = ((nh + F32(0.02) * far) / (no + F32(0.02))).astype(F32)      # the units right beside it: from a high one the mortar runs down to a low one
    inside = np.maximum(e, zero)
    drift, lump = wall(1, 5, 4, 0.55), wall(2, f * 3, 4, 0.65)
    swipe = wall(3, (max(f * 3 // 8, 2), max(f * 5 // 8, 3)), 4, 0.6)       # where the trowel dragged mortar over the faces
    rub = wall(4, (max(f * 3 // 2, 2), min(f * 5, 256)), 3, 0.7)            # drag marks along the stroke
    sand, speck = wall(5, f * 4, 9, 0.62), wall(6, f * 40, 4, 0.7)
    fine = wall(20, f * 18, 5, 0.72)                            # the sand itself: everywhere, also on trowelled mortar
    grit = _smooth(0.18, 0.34, wall(7, min(f * 13, 256), 1, 0.5))
    # seen from the side the mortar is a U: level with each unit where it meets it, lowest in the middle of the joint
    fill = F32(p["mortar"])
    sunk = one - _smooth(-np.maximum(half * gap / c, F32(0.35)), F32(0.32), e)
    # a trowel that slipped: thick smears over a few units, more of them the fuller the joints
    smear = np.maximum(swipe - F32(0.66) * (one - fill), zero)
    level = F32(1.2) * (fill - F32(0.70)) + F32(0.45) * np.maximum(far - near, zero)
    depth = (F32(0.03) + F32(0.38) * (one - fill)) * np.clip(one + F32(2.2) * wall(8, f * 2, 3, 0.6), F32(0.2), F32(2.2))
    # trowelled skin, and patches where it weathered off to the sand and stones inside; laps where one stroke ends on another;
    # stretches of joint eaten out deep; lumps that fell out
    eaten = _smooth(-0.02, 0.035, wall(12, max(f, 3), 8, 0.62) + F32(0.5) * wear - F32(0.225)) * min(F32(8) * wear, one)
    laps = _smooth(0.0, 0.02, wall(13, (max(f // 2, 2), max(f, 3)), 7, 0.55) - F32(0.03))
    raked = _smooth(0.18, 0.40, wall(14, (max(f * 3 // 4, 2), max(f * 3 // 2, 3)), 5, 0.6) + F32(0.12) * wear)
    fell, _ = holes(rng.hash_seed(rng.hash_seed(s, 6), 15), U, V, max(f * 3, 4), F32(0.02) + F32(0.10) * wear, W)
    stones, _ = bumps(rng.hash_seed(rng.hash_seed(s, 6), 16), U, V, f * 28, F32(0.05) + F32(0.25) * eaten, W)
    # sand grains packed side by side: round tops, dark creases between them
    grain = np.abs(wall(18, f * 14, 6, 0.62))
    bed = (near + level - sunk * (depth + F32(0.45) * raked) + F32(0.15) * drift + F32(1.6) * smear + F32(0.10) * laps - F32(0.12) * eaten
           - F32(0.9) * fell + F32(0.40) * stones + F32(0.30) * (F32(0.5) + eaten) * grain
           + F32(0.14) * lump - (F32(0.12) * inside + F32(0.32) * np.minimum(inside, F32(0.6))) * (one - F32(0.8) * _smooth(0.0, 0.10, smear))
           + F32(0.45) * (F32(0.30) + F32(0.80) * eaten) * sand + F32(0.30) * fine + F32(0.05) * speck + F32(0.05) * grit + F32(0.05) * rub * (one - eaten)).astype(F32)
    # in stretches the mortar crumbled away beside the unit, which stands out as a ledge there; where most of it went, a
    # narrow ragged gap with real depth. None under a smear
    # It goes mostly under a unit, where the wet gets in, and seldom above one: up = 1 below the unit, 0 above it
    step = max(int(np.floor(F32(0.35) * c + half)), 1)
    up = np.clip(F32(0.22) + F32(2.4) * (roll_get(no, -step, 0) - roll_get(no, step, 0)), F32(0.03), one)
    split = (up * _smooth(0.0, 0.30, own(62, 4, 3, 0.45) + F32(0.35) * wear - F32(0.29) + F32(0.24) * (r(34) - half)) * min(F32(4) * wear, one)
             * (F32(0.4) if rubble else one) * (one - _smooth(0.0, 0.10, smear))).astype(F32)
    torn_e = e + F32(0.22) * sand + F32(0.55) * lump
    bed = (bed - split * F32(0.22) * _smooth(-0.90, -0.05, e)
           - split * (F32(0.25) + F32(1.1) * r(35) * r(35)) * (one - _smooth(0.5, 1.0, -torn_e / ((F32(0.03) + F32(0.55) * split) * np.clip(F32(1.25) + F32(5) * own(63, 9, 2, 0.6), F32(0.1), F32(3)))))).astype(F32)
    # on a face the mortar is a thin smear that follows it, so a buried unit still shows its outline; thick only near
    # the joint and where the trowel left a lump
    lim = (F32(0.14) + F32(0.9) * _smooth(0.26, 0.42, swipe)).astype(F32)
    full = (bed - hu).astype(F32)                               # how thick the mortar lies on the unit
    lap = np.where(full > 0, full + (lim * (one - np.exp(-np.maximum(full, zero) / lim)) - full) * _smooth(0.0, 2.5, e), full).astype(F32)
    bed = (hu + lap).astype(F32)
    q = np.maximum(BANK - np.abs(lap), zero) / BANK
    thick = (np.maximum(lap, zero) + q * q * BANK * F32(0.25)).astype(F32)
    # a trowelled edge is crisp in some places, and in others the mortar thins out to a grey film
    feather = (half if rubble else F32(0.15)) * _smooth(-0.05, 0.25, wall(19, f * 2, 3, 0.55))
    cover = _smooth(F32(-0.13) - F32(0.3) * feather, F32(-0.08) + feather, lap + (F32(0.20) * wall(11, f * 6, 8, 0.72) if rubble else F32(0.08) * wall(11, f * 20, 5, 0.72))
                    + F32(0.40) * np.minimum(inside, one) * wall(17, f * 2, 5, 0.6))          # a thin skin tears
    # dirt and lime: a rim round every face, wide on some units, patches with a clear border, and a few units under it all
    rim = np.exp(-inside * (F32(0.5) + F32(2.0) * r(16)))
    dirty = r(15) * r(15)
    stain = (wall(9, max(f, 4), 8, 0.66) + F32(0.9) * np.maximum(swipe - F32(0.05), zero)).astype(F32)     # and where the trowel wiped
    film = np.maximum(_smooth(0.14, 0.50, F32(0.60) * rim + F32(0.8) * stain + F32(0.60) * dirty),
                      F32(0.85) * _smooth(0.0, 0.05, own(33, 3, 8, 0.66) + half * stain - F32(0.09) + F32(0.20) * dirty)).astype(F32)
    lost = np.clip((cut - hu) * F32(2), 0, 1) * on
    load = wall(10, 4, 3, 0.6)
    tone = np.clip(half + half * (r(13) - half) + F32(0.15) * load + F32(1.1) * mott + half * own(4, 10, 3, 0.8)
                   - F32(0.55) * burnt, 0, 1).astype(F32)

    def out(x):
        return np.clip(F32(0.8) + F32(0.2) * x, zero, one).astype(F32)

    return {"height": out(hu + thick), "units": out(hu), "mortar": out(bed), "pits": (holed * on * (one - cover)).astype(F32), "id": ident, "gap": cover,
            "damage": (np.maximum(np.maximum(np.maximum(spall, broken), np.maximum(flaked, bare)), lost) * (one - cover) + eaten * cover).astype(F32), "film": film.astype(F32), "tone": tone,
            "uv": uv}
