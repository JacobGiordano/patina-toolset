"""numpy reference for bricks (patina/tex/wgsl/pattern/bricks_face.wgsl, bricks_mask.wgsl, bricks_bed.wgsl): a brick wall, brick by brick.

Lengths and heights in u = a seventh of a course (brick and joint), about 1 cm on a wall of ordinary bricks; the node returns height / 7, so that
relief = the height of a course is true to scale. 0 is the usual plane of the faces.

1. Where the bricks lie: laid in a bond (``bond``, ``count``), courses and upright joints straying a little, or the pieces another node or
   ``patina measure`` gives (``id``). The outline of a piece that is given is what shows, so the brick goes on a little under the mortar.
2. What kind of brick each one is: how rough, how much was knocked off, whether it was overburnt. Drawn with long tails: most are ordinary, a few are not.
3. The outline wanders, corners are round each in its own way. The face: bow, clouds, press marks, skin torn off by the wire (``torn``), folds
   (``creased``), bowls where a pebble was (``pits``), several together on one part of the brick.
4. What broke off (``chips``) slopes down from the face to the rim; the joint fills what is missing. ``spalled``: the fired skin is off.
5. The kiln: a smoky middle with ragged borders, bands where other bricks lay across, melted iron (``spots``), patches of another clay, grains.
6. The mortar clings to the bricks and sinks to the middle of the joint. It is packed sand under a cement skin that has washed off in places.
   ``smear`` leaves it on the rims of the bricks, more on some stretches of the wall than on others; ``aged`` washes it out and digs holes.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.blur import blur_field
from patina.tex.reference.detail import holes
from patina.tex.reference.fractal import noise, perlin, smooth
from patina.tex.reference.spatial import wrap_delta
from patina.tex.reference.stone_faces import outlines

F32, U32 = np.float32, np.uint32
FREE = 16384
BONDS = ("running", "third", "flemish", "english", "stack", "common", "wild")


def _f(v):
    return np.asarray(v, F32)


def _draw(key, k):
    return rng.u01(rng.hash2(key, _u32(k), U32(77)))


def _u32(v):
    return np.asarray(v).astype(np.int64).astype(U32)


def _u(h, c):
    return rng.u01(rng.hash2(h, U32(c), U32(0)))


def _bn(key, k, x, y, size, octaves, gain, U):
    """Fractal noise in the frame of a brick, about -1..1: features about size wide and tall (u); what is finer than a texel fades out."""
    s = rng.hash_seed(key, U32(k))
    qx, qy = _f(x / _f(size[0])), _f(y / _f(size[1]))
    cx, cy = _f(F32(0.8) * qx - F32(0.6) * qy + F32(9) * _draw(s, 1)), _f(F32(0.6) * qx + F32(0.8) * qy + F32(9) * _draw(s, 2))
    cell = np.broadcast_to(_f(np.minimum(size[0], size[1]) * F32(U)), qx.shape)
    amp, out, total = F32(1), np.zeros(qx.shape, F32), np.zeros(qx.shape, F32)
    for o in range(octaves):
        w = np.clip(F32(2) - F32(2) / cell, F32(0), F32(1))
        if not (w > 0).any():
            break
        out = _f(out + amp * w * perlin(rng.hash_seed(s, U32(o)), cx, cy, (FREE, FREE)))
        total = _f(total + np.where(w > 0, amp, F32(0)))
        amp, cell = F32(amp * F32(gain)), cell * F32(0.5)
        cx, cy = _f(F32(1.6) * cx - F32(1.2) * cy + F32(0.37)), _f(F32(1.2) * cx + F32(1.6) * cy + F32(0.37))
    return _f(F32(2.1) * out / np.maximum(total, F32(1e-6)))


def _cells(s, x, y):
    """For the nine cells round each point: (random number of the cell, way from its point to here)."""
    ix, iy = np.floor(x), np.floor(y)
    fx, fy = _f(x - ix), _f(y - iy)
    for gy in (-1, 0, 1):
        for gx in (-1, 0, 1):
            h = rng.hash2(s, _u32(np.mod(ix.astype(np.int64) + gx, FREE)), _u32(np.mod(iy.astype(np.int64) + gy, FREE)))
            yield h, _f(fx - (F32(gx) + _u(h, 0))), _f(fy - (F32(gy) + _u(h, 1)))


def _scoop(key, k, x, y, size):
    s = rng.hash_seed(key, U32(k))
    low = F32(9)
    for h, dx, dy in _cells(s, _f(x / F32(size[0]) + F32(9) * _draw(s, 1)), _f(y / F32(size[1]) + F32(9) * _draw(s, 2))):
        low = np.minimum(low, _f(F32(0.9) * _u(h, 2) + F32(1.6) * (dx * (_u(h, 3) - F32(0.5)) + dy * (_u(h, 4) - F32(0.5))) + F32(0.9) * (dx * dx + dy * dy)))
    return low


def _blots(key, k, x, y, big, share, rag, U):
    s, cell, out = rng.hash_seed(key, U32(k)), F32(2.2 * big), np.zeros(x.shape, F32)
    for h, dx, dy in _cells(s, _f(x / cell + F32(9) * _draw(s, 1)), _f(y / cell + F32(9) * _draw(s, 2))):
        c = _u(h, 2)
        r = _f(F32(big) * (F32(0.12) + F32(0.88) * c * c * c))
        t = _f(r * (F32(1) + F32(0.75) * rag) - np.hypot(dx * cell * (F32(0.75) + F32(0.4) * _u(h, 5)), dy * cell))
        faint = np.minimum(F32(1), (r * U) * (r * U))
        v = faint * np.clip(t / np.maximum(F32(0.12) * r, F32(0.7) / U) + F32(0.5), 0, 1) * (F32(0.8) + F32(0.2) * _u(h, 4))
        out = np.where(_u(h, 3) < share, np.maximum(out, _f(v)), out)
    return out


def _bowls(key, k, x, y, big, share, U):
    s, cell = rng.hash_seed(key, U32(k)), F32(2.2 * big)
    deep, mask = np.zeros(x.shape, F32), np.zeros(x.shape, F32)
    for h, dx, dy in _cells(s, _f(x / cell + F32(9) * _draw(s, 1)), _f(y / cell + F32(9) * _draw(s, 2))):
        dx, dy, c = dx * cell, dy * cell, _u(h, 2)
        r = _f(F32(big) * (F32(0.15) + F32(0.85) * c * c))
        turn = F32(6.2832) * _u(h, 5)
        co, si = _f(np.cos(turn)), _f(np.sin(turn))
        ex, ey = _f((co * dx + si * dy) / r), _f((F32(1) + F32(0.6) * _u(h, 6)) * (co * dy - si * dx) / r)
        q = np.maximum(F32(1) - (ex * ex + ey * ey), F32(0))
        faint, on = np.minimum(F32(1), (r * U) * (r * U)), _u(h, 3) < share
        deep = np.where(on, np.maximum(deep, _f(faint * r * (F32(0.10) + F32(0.32) * _u(h, 4)) * q * (F32(2) - q))), deep)
        mask = np.where(on, np.maximum(mask, _f(faint * np.clip(F32(1.8) * q, 0, 1))), mask)
    return deep, mask


def _cut_at(b, s, row, x, cx):
    """Borders of the bricks of a course, in bricks: (left, right, number) of the one at x."""
    odd = _f(row & 1)

    def even(shift):
        i = np.floor(_f(x - shift))
        return _f(i + shift), _f(i + F32(1) + shift), np.mod(i, cx)

    if b in ("flemish", "wild"):
        shift = F32(0.5) * odd if b == "flemish" else _f(np.floor(F32(6) * rng.u01(rng.hash2(s, _u32(row), U32(9)))) / F32(6))
        z = _f(x - shift)
        i = np.floor(z)
        f, n = _f(z - i), np.mod(i, cx)
        mid = np.full(z.shape, F32(2 / 3))
        if b == "wild":
            mid = np.where(rng.u01(rng.hash2(s, _u32(n), _u32(100 + row))) < 0.5, F32(1 / 3), mid)
        long = f < mid
        return np.where(long, _f(i + shift), _f(i + mid + shift)), np.where(long, _f(i + mid + shift), _f(i + F32(1) + shift)), np.where(long, 2 * n, 2 * n + 1)
    if b == "stack":
        return even(F32(0))
    if b == "third":
        return even(_f(row % 3) / F32(3))
    lo, hi, no = even(F32(0) if b == "english" else F32(0.5) * odd)
    if b == "running":
        return lo, hi, no
    headers = (row & 1) == 1 if b == "english" else row % 6 == 5
    i = np.floor(_f(F32(2) * x - F32(0.5)))
    return (np.where(headers, _f(F32(0.5) * (i + F32(0.5))), lo), np.where(headers, _f(F32(0.5) * (i + F32(1.5))), hi), np.where(headers, np.mod(i, 2 * cx), no))


def _laid(s, U_, V_, size, p, U):
    (h, w), (cx, cy), v = size, p["count"], F32(p["variety"])
    line = lambda r: _f((rng.u01(rng.hash2(s, _u32(np.mod(r, cy)), U32(5))) - F32(0.5)) * F32(0.09) * v)
    y = _f(V_ * F32(cy) + F32(0.05) * v * noise(rng.hash_seed(s, U32(6)), U_, V_, (2, 2), F32(w), 2, 0.5))
    r = np.floor(y).astype(np.int64)
    r = np.where(y < _f(r) + line(r), r - 1, np.where(y >= _f(r + 1) + line(r + 1), r + 1, r))
    top, end, row = _f(_f(r) + line(r)), _f(_f(r + 1) + line(r + 1)), np.mod(r, cy)
    x = _f(U_ * F32(cx) + F32(0.16) * v * (rng.u01(rng.hash2(s, _u32(row), U32(8))) - F32(0.5)))
    brick = F32(F32(w) / F32(cx) / U)
    amp, s7 = F32(F32(1.5) * v * v / brick), rng.hash_seed(s, U32(7))
    stray = lambda q: _f((rng.u01(rng.hash2(s7, _u32(row), _u32(np.mod(np.rint(q * F32(12)).astype(np.int64), 12 * cx)))) - F32(0.5)) * amp)
    a, b, no = _cut_at(p["bond"], s, row, x, cx)
    lo, hi = _f(a + stray(a)), _f(b + stray(b))
    before, after = x < lo, x >= hi
    a1, _, n1 = _cut_at(p["bond"], s, row, _f(a - F32(0.01)), cx)
    _, b2, n2 = _cut_at(p["bond"], s, row, _f(b + F32(0.01)), cx)
    after &= ~before
    lo, hi, no = (np.where(before, _f(a1 + stray(a1)), np.where(after, hi, lo)), np.where(before, lo, np.where(after, _f(b2 + stray(b2)), hi)),
                  np.where(before, n1, np.where(after, n2, no)))
    ku, kv = brick, F32(F32(h) / F32(cy) / U)
    half = F32(0.5)
    return (_u32(1 + row * 2 * cx + no.astype(np.int64)), _f((x - half * (lo + hi)) * ku), _f((y - half * (top + end)) * kv),
            _f(half * (hi - lo) * ku), _f(half * (end - top) * kv), np.full(x.shape, F32(99)))


def _given(pieces, U):
    h, w = pieces.shape
    (ny, nx), reach = outlines(pieces)
    py, px = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    dx, dy = wrap_delta(px - nx, w), wrap_delta(py - ny, h)
    none, out = nx < 0, pieces == 0
    side = np.where(none, F32(99), _f(np.sqrt(_f(dx * dx + dy * dy)) / U))
    ox, oy = np.where(out, dx, 0), np.where(out, dy, 0)
    own = np.where(out, np.where(none, U32(0), pieces[np.maximum(ny, 0), np.maximum(nx, 0)]), pieces).astype(U32)
    box = reach[np.mod(py - oy, h), np.mod(px - ox, w)]
    half = F32(0.5)
    lost = out & none
    pick = lambda v, c: np.where(lost, F32(c), _f(v))
    return (own, pick((half * (box[..., 0] - box[..., 2]) + _f(ox)) / U, 0), pick((half * (box[..., 1] - box[..., 3]) + _f(oy)) / U, 0),
            pick(half * (box[..., 0] + box[..., 2] + F32(1)) / U, 1), pick(half * (box[..., 1] + box[..., 3] + F32(1)) / U, 1), pick(np.where(out, -side, side), 0))


def _sand(key, U_, V_, n, W):
    """Packed grains: (height of the grain here, about -0.5..0.5; its own number 0..1). Finer than the texels they fade out."""
    seen = F32(np.clip(F32(1.6) - F32(2) * F32(n) / W, 0, 1))
    if seen <= 0:
        return np.zeros(U_.shape, F32), np.full(U_.shape, F32(0.5))
    x, y = _f(U_ * F32(n)), _f(V_ * F32(n))
    ix, iy = np.floor(x), np.floor(y)
    fx, fy = _f(x - ix), _f(y - iy)
    top, own = np.full(x.shape, F32(-1)), np.full(x.shape, F32(0.5))
    for gy in (-1, 0, 1):
        for gx in (-1, 0, 1):
            h = rng.hash2(key, _u32(np.mod(ix + gx, n)), _u32(np.mod(iy + gy, n)))
            dx, dy, big = _f(fx - (F32(gx) + _u(h, 0))), _f(fy - (F32(gy) + _u(h, 1))), _u(h, 2)
            z = _f(F32(0.35) + F32(0.65) * big - (dx * dx + dy * dy) * (F32(2.6) - F32(1.4) * big))
            own, top = np.where(z > top, _u(h, 3), own), np.maximum(top, z)
    return _f(seen * (np.maximum(top, F32(-0.2)) - F32(0.45))), _f(F32(0.5) + (own - F32(0.5)) * seen)


def _mix(a, b, t):
    return _f(a + (b - a) * t)


def bricks(ctx, inputs, params):
    w, h = ctx.size
    p, pieces = params, inputs.get("id")
    size = F32(p["size"]) if pieces is not None else F32(h / p["count"][1])
    U, W, one, half = F32(size / F32(7)), F32(w), F32(1), F32(0.5)
    vv, uu = np.meshgrid(_f((np.arange(h, dtype=F32) + half) / F32(h)), _f((np.arange(w, dtype=F32) + half) / F32(w)), indexing="ij")
    s = rng.hash_seed(U32(ctx.seed), U32(p["seed"]))
    v, torn, worn, recess, smear, aged = (F32(p[k]) for k in ("variety", "torn", "worn", "recess", "smear", "aged"))
    own, bx, by, bw, bh, bside = _given(np.asarray(pieces, U32), U) if pieces is not None else _laid(s, uu, vv, (h, w), p, U)
    me = rng.hash_seed(rng.hash_seed(s, U32(9)), own)
    d = lambda k: _draw(me, k)
    bn = lambda k, x, y, sz, o, g: _bn(me, k, x, y, sz, o, g, U)

    rough_, hurt = d(1) ** 3, d(2) ** 3
    odd = one - smooth(0.0, 0.004, d(3) - F32(0.09) * v)
    own_rough = _f(_mix(one, F32(0.35) + F32(2.2) * rough_, v) + F32(0.6) * odd)

    # 1. its place
    gone = F32(half * F32(p["joint"]) / U)
    ax, ay = _f(d(4) * d(5) * F32(1.1) * v + F32(0.22) * odd), _f(d(6) * d(7) * F32(0.75) * v + F32(0.22) * odd)
    cx, cy = _f(d(8) * d(9) * F32(1.1) * v + F32(0.22) * odd), _f(d(10) * d(11) * F32(0.75) * v + F32(0.22) * odd)
    shrink = F32(0.0 if pieces is not None else 0.7)
    hx, hy = np.maximum(_f(bw - gone - half * shrink * (ax + cx)), F32(0.4)), np.maximum(_f(bh - gone - half * shrink * (ay + cy)), F32(0.4))
    atx, aty = _f(bx - half * shrink * (ax - cx)), _f(by - half * shrink * (ay - cy))
    lean = _f(F32(0.030) * v * (d(12) - half) * np.minimum(one, F32(9) / np.maximum(hx, hy)))
    lx, ly = _f(atx + lean * aty), _f(aty - lean * atx)
    turned = hy > F32(1.3) * hx
    x, y = np.where(turned, ly, lx), np.where(turned, -lx, ly)
    hlx, hly = np.where(turned, hy, hx), np.where(turned, hx, hy)

    # 2. the outline
    corner = d(20 + (lx > 0) + 2 * (ly > 0))
    rc = np.minimum(_f(F32(0.18) + (F32(0.25) + F32(1.1) * v * v) * corner * corner + F32(2.2) * worn * (F32(0.4) + corner)), F32(0.45) * np.minimum(hx, hy))
    ex, ey = _f(np.abs(lx) - (hx - rc)), _f(np.abs(ly) - (hy - rc))
    side = _f(rc - np.hypot(np.maximum(ex, 0), np.maximum(ey, 0)) - np.minimum(np.maximum(ex, ey), 0))
    if pieces is not None:
        side = _f(np.minimum(side, bside - gone) + F32(0.22) * (one - np.clip(F32(2.2) * recess, 0, 1)))
    crumb = bn(21, x, y, (0.45, 0.45), 4, 0.6)
    side = _f(side + (F32(0.04) + F32(0.34) * v * v + F32(0.10) * odd + half * worn) * bn(20, x, y, (3.2, 2.2), 5, 0.55)
              + (F32(0.025) + F32(0.06) * torn + F32(0.12) * worn) * crumb * np.minimum(own_rough, F32(1.6)))

    # 3. the face
    fine = bn(27, x, y, (0.5, 0.4), 6, 0.78)
    bow = bn(25, x, y, (9.0, 5.0), 2, 0.5)
    cloud = bn(50, x, y, (6.0, 3.2), 5, 0.55)
    back = np.maximum(_f(v * v * (F32(0.22) * (d(30) - half) - F32(0.3) * d(31) ** 9)), F32(0.06) - max(recess, F32(0)))
    face = _f(back + v * v * (F32(0.12) * (d(32) - half) * x / hlx + F32(0.10) * (d(33) - half) * y / hly)
              + (F32(0.05) + F32(0.14) * v * d(34) * d(34) + F32(0.3) * odd) * bow + F32(0.05) * v * cloud + F32(0.045) * (F32(0.45) + F32(0.55) * own_rough) * fine)
    drag = bn(26, x, _f(y + F32(0.03) * (d(35) - half) * x), (5.0, 0.42), 4, 0.6)
    face = _f(face + F32(0.022) * own_rough * drag * smooth(-0.3, 0.6, bow + cloud))
    tears = np.zeros(x.shape, F32)
    if torn > 0:
        tear = _f(torn * smooth(-0.55, 0.25, bn(36, x, y, (6.0, 3.0), 3, 0.5) + F32(1.6) * (d(37) - F32(0.35)) * v) * _mix(one, own_rough, F32(0.6)))
        wx, wy = _f(x + F32(0.40) * bn(38, x, y, (0.9, 0.9), 5, 0.65)), _f(y + F32(0.30) * bn(39, x, y, (0.9, 0.9), 5, 0.65))
        k = _f(F32(0.7) + F32(0.6) * d(49))
        t1 = _f(F32(2.0) * bn(40, wx, wy, (F32(3.6) * k, F32(1.5) * k), 5, 0.55))
        t2 = _f(F32(1.8) * bn(41, wx, wy, (F32(0.38) * (F32(3.6) * k), F32(0.38) * (F32(1.5) * k)), 4, 0.6))
        f1, f2 = _f(t1 - np.floor(t1)), _f(t2 - np.floor(t2))
        s1, s2 = np.floor(t1) + smooth(0.0, 0.22, f1) - F32(0.35) * f1, np.floor(t2) + smooth(0.0, 0.3, f2) - F32(0.35) * f2
        tears = _f(tear * (F32(0.17) * s1 + F32(0.06) * s2))
        face = _f(face + tears)
    fold, creased = np.zeros(x.shape, F32), F32(p["creased"])
    if creased > 0:
        f = bn(42, x, _f(F32(1.5) * y + half * x * (d(43) - half)), (4.5, 1.8), 4, 0.5)
        for k in range(3):
            lap = _f(f - F32(0.42) + F32(0.36) * F32(k) + F32(0.03) * fine)
            lip = _f(smooth(0.05, 0.4, bn(44 + k, x, y, (3.2, 2.0), 3, 0.5) + F32(0.9) * (creased - F32(0.55)) + half * v * (d(47 + k) - half)) * smooth(-0.03, 0.0, lap))
            face = _f(face - lip * np.exp(-np.maximum(lap, 0) / F32(0.14)) * (F32(0.12) + F32(0.22) * d(51 + k)) * np.minimum(own_rough, F32(1.8)))
            fold = np.maximum(fold, _f(lip * (one - smooth(0.01, 0.07, lap))))
    pitted = _f(F32(p["pits"]) * _mix(F32(0.35), F32(2.4) * d(54) ** F32(2.5) + F32(0.1), v))
    rag, grit, ragged = bn(55, x, y, (0.35, 0.35), 5, 0.65), bn(59, x, y, (0.4, 0.4), 5, 0.75), bn(22, x, y, (1.2, 1.2), 5, 0.6)
    herd = np.clip(F32(0.55) + F32(1.5) * bn(24, x, y, (5.0, 3.5), 2, 0.5), F32(0.05), F32(1.6))
    wx, wy = _f(x + F32(0.09) * (rag + F32(1.4) * ragged)), _f(y + F32(0.07) * (grit + F32(1.4) * ragged))
    (d1, m1), (d2, m2) = _bowls(me, 56, wx, wy, 0.55, F32(0.8) * pitted * herd, U), _bowls(me, 48, wx, wy, 0.20, F32(1.1) * pitted * herd, U)
    pit = np.maximum(m1, m2)
    face = _f(face - np.maximum(d1, d2))

    # 4. what broke off
    rock = _scoop(me, 58, x, y, (1.5, 1.0))
    cut = np.full(x.shape, F32(9))
    damage = _f(F32(p["chips"]) * _mix(F32(0.45), F32(0.12) + F32(2.3) * hurt, v))
    for k in range(7):
        key = rng.hash_seed(me, U32(100 + k))
        e = lambda i: _draw(key, i)
        big = e(1)
        r = np.minimum(_f((F32(0.18) + half * big + F32(2.2) * big ** 9) * (F32(0.35) + F32(0.9) * np.minimum(damage, F32(1.6)))), F32(0.65) * np.minimum(hx, hy))
        mx, my = np.sign(e(2) - half), np.sign(e(3) - half)
        if k >= 2:
            level = e(4) * (hx + hy) < hx
            at = _f(F32(2) * e(5) - one)
            mx, my = np.where(level, at, mx), np.where(level, my, at)
        dx, dy = _f(lx - mx * hx), _f(ly - my * hy)
        upright = (np.abs(mx) == 1) & (np.abs(my) < 1)
        rx, ry = _f(dx * np.where(upright, one, F32(0.62))), _f(dy * np.where(upright, F32(0.62), one))
        gx, gy = (np.abs(mx) >= F32(0.999)) if k >= 2 else one, (np.abs(my) >= F32(0.999)) if k >= 2 else one
        nx, ny = _f(mx * gx + half * (e(7) - half)), _f(my * gy + half * (e(8) - half))
        flat = _f(-(rx * nx + ry * ny) / np.hypot(nx, ny))
        length = _f(np.hypot(rx, ry))
        far = _f(np.maximum(length - F32(1.35) * r, _mix(length, flat * F32(1.25), F32(0.35) + F32(0.6) * e(9)) - r) + F32(0.28) * np.minimum(r, one) * ragged)
        depth = np.maximum(_f(F32(0.08) + (F32(0.35) + F32(0.45) * e(6)) * far), _f(F32(-0.30) - F32(0.6) * e(10)))
        cut = np.where(e(0) < F32(0.85) * damage, np.minimum(cut, depth), cut)
    off = d(60) < F32(p["spalled"])
    blown = np.where(off, smooth(0.0, 0.06, bn(61, x, y, (8.0, 4.5), 6, 0.58) + F32(1.2) * d(62) - F32(0.62)), F32(0))
    face = _f(face - blown * (F32(0.25) + half * d(63) * smooth(0.0, 1.2, side) + F32(0.28) * rock + F32(0.07) * grit))
    floor = _f(back + cut + F32(0.36) * (rock - F32(0.45)) + F32(0.05) * grit)
    hit = cut < 3
    lost = np.where(hit, smooth(0.0, 0.12, face - floor), F32(0))
    broken = np.where(hit, np.maximum(F32(0.8) * blown, smooth(0.0, 0.05, face - floor)), F32(0.8) * blown).astype(F32)
    face = np.where(hit, np.minimum(face, floor), face)
    soft = _f((F32(0.20) + F32(0.16) * smooth(-0.3, 0.6, bn(64, x, y, (3.0, 3.0), 2, 0.5)) + F32(0.9) * worn) * _mix(one, F32(0.6) + F32(0.8) * d(65), v))
    z = one - np.clip(side / soft, 0, 1)
    face = _f(face - soft * (one - np.sqrt(np.maximum(one - z * z, 0))))
    high = np.maximum(_f(face + F32(1.6) * np.minimum(side, 0)), F32(-3))

    # 5. the kiln
    qx, qy = _f(x / hlx), _f(y / hly)
    far = _f((np.abs(qx + F32(0.35) * (d(70) - half)) ** 3 + np.abs(qy + half * (d(71) - half)) ** 3) ** F32(1 / 3))
    edge = _f(F32(0.30) + F32(0.55) * d(72))
    mottle = bn(83, _f(x + half * rag), _f(y + half * ragged), (3.0, 1.7), 6, 0.66)
    core = _f((one - _between(edge - F32(0.22), edge + F32(0.16), far + F32(0.26) * cloud + F32(0.34) * mottle + F32(0.10) * grit)) * smooth(0.20, 0.8, d(73)))
    mid_, wide_, rim = _f(F32(1.7) * (d(74) - half)), _f(F32(0.10) + F32(0.32) * d(75)), _f(F32(0.03) + F32(0.10) * d(76))
    band = np.where(d(77) < F32(0.55), (one - _between(wide_ - rim, wide_ + rim, np.abs(qx - mid_ + F32(0.05) * cloud + F32(0.05) * mottle)))
                    * (F32(0.4) + F32(0.6) * d(78)) * (F32(0.75) + F32(0.35) * cloud), F32(0))
    iron, spots_ = d(79) ** 2, F32(p["spots"])
    flock = smooth(-0.5, 0.5, bn(80, x, y, (4.0, 2.5), 3, 0.5))
    wx, wy = _f(x + F32(0.55) * (rag + F32(0.8) * ragged)), _f(y + F32(0.55) * F32(0.8) * rag)
    spots = np.maximum(_blots(me, 81, wx, wy, 0.9, spots_ * (F32(0.35) + F32(0.9) * iron) * (F32(0.4) + core) * (F32(0.3) + flock), F32(0.9) * grit, U),
                       _blots(me, 82, wx, wy, 0.22, spots_ * (F32(0.35) + F32(0.9) * iron), F32(0.8) * grit, U))
    speck = np.clip(half + half * (_blots(me, 84, x, y, 0.13, F32(0.5), rag, U) - _blots(me, 85, x, y, 0.16, F32(0.45), rag, U)) + F32(0.10) * fine, 0, 1)
    patch = _f(half + half * np.clip(F32(1.7) * mottle + F32(0.35) * fine * np.abs(mottle), -1, 1))
    shade = _f((one + F32(0.10) * cloud + F32(0.05) * drag + F32(0.16) * fine + F32(0.06) * rag + F32(0.10) * grit * broken) * (one - F32(0.35) * pit)
               * (one - F32(0.40) * fold) * (one + half * np.clip(tears, F32(-0.25), F32(0.15))))
    no = own == 0
    if no.any():
        high, side, shade, patch, speck = (np.where(no, F32(c), q) for q, c in ((high, -3), (side, -9), (shade, 1), (patch, 0.5), (speck, 0.5)))
        broken, lost, core, band, spots, pit, fold = (np.where(no, F32(0), q) for q in (broken, lost, core, band, spots, pit, fold))
    band, hollows = np.clip(band, 0, 1), np.maximum(pit, fold)

    # 6. the mortar
    on, plate = np.clip(_f(side * U + half), 0, 1), np.maximum(high, F32(-0.6))
    s3, wide, tight = rng.hash_seed(s, U32(31)), F32(0.32) * size / F32(7), F32(0.12) * size / F32(7)
    w_on, w_plate, t_plate = blur_field(on, wide), blur_field(plate, wide), blur_field(plate, tight)
    f = max(round(w / float(size)), 1)
    fr = lambda k, n, o, g: noise(rng.hash_seed(s3, U32(k)), uu, vv, n, W, o, g)
    area, slow, mid, lump = fr(10, max(f // 7, 1), 3, 0.6), fr(1, max(f // 2, 2), 3, 0.5), fr(2, f * 2, 5, 0.6), fr(3, f * 9, 6, 0.75)
    (g1, n1), (g2, n2) = _sand(rng.hash_seed(s3, U32(4)), uu, vv, f * 46, W), _sand(rng.hash_seed(s3, U32(9)), uu, vv, f * 95, W)
    bare = smooth(-0.25, 0.45, slow + mid + F32(0.6) * lump)
    sand = _f((F32(0.012) + F32(0.05) * bare) * g1 + F32(0.03) * g2 + F32(0.11) * lump)
    dug, hole = holes(rng.hash_seed(s3, U32(5)), uu, vv, f * 11, F32(0.03) + F32(0.25) * aged, W)
    out_, in_ = np.maximum(-side, 0), np.maximum(side, 0)
    sink, lip = smooth(-0.25, 0.55, out_ + F32(0.10) * mid), np.clip(F32(2) * w_on, 0, 1)
    bed = _f(-recess * _mix(F32(0.45), one, sink) - (one - lip * lip) * (F32(0.08) + F32(0.45) * F32(p["hollow"])) + (F32(0.15) + F32(0.35) * aged) * (slow + half * area)
             + (F32(0.10) + F32(0.35) * aged) * mid + sand)
    over = smooth(F32(0.62) - F32(0.75) * smear, F32(0.80) - F32(0.60) * smear, half + F32(0.8) * fr(6, f, 6, 0.6) + F32(0.35) * mid + F32(0.7) * area)
    reach = one - smooth(0.0, F32(0.30) + F32(2.6) * smear, in_ + (F32(0.25) + F32(1.2) * smear) * (mid + half * lump))
    skim = _f(over * reach * F32(smear >= F32(0.001)))
    bed = _mix(bed, np.maximum(bed, _f(t_plate + F32(0.10) * skim + F32(0.8) * sand)), skim * (side >= F32(-0.4)))
    bed = _f(bed - F32(3) * _between(F32(0.05), F32(0.6) + F32(0.4) * broken, side + F32(0.15) * mid) * (one - smooth(0.0, 0.4, skim)) * (one - lost))
    k = F32(F32(0.7) / U + F32(0.05))
    stone = _f(smooth(-k, k, high - bed) * (one - smooth(0.35, 0.7, out_)))
    bed = _f(bed - F32(0.45) * dug)
    loose = _f(smooth(0.22, 0.34, fr(7, f, 4, 0.55) + F32(0.30) * aged - F32(0.12)) * np.exp(-((side + F32(0.05)) / max(F32(0.06), F32(0.8) / U)) ** 2) * (one - skim))
    bed = _f(bed - F32(0.35) * loose)
    q = np.maximum(F32(0.10) - np.abs(high - bed), 0) / F32(0.10)
    height = _f(np.maximum(high, bed) + F32(0.25) * F32(0.10) * q * q)
    hollow = _f(np.clip(F32(0.55) * (high - t_plate) + F32(0.22) * (high - w_plate), F32(-0.30), F32(0.16)) * smooth(0.0, 0.5, side))
    clay = np.clip(shade * (one + hollow) - half + F32(0.10) * area, 0, 1)
    rim = np.exp(-out_ / F32(0.22)) * (one - skim)
    lime = np.clip(half + F32(0.10) * area + F32(0.10) * slow + F32(0.16) * mid + F32(0.20) * lump + (F32(0.04) + F32(0.12) * bare) * g1
                   + F32(0.10) * (n1 - half) * (F32(0.3) + bare) + F32(0.07) * (n2 - half) + F32(0.06) * g2 - F32(0.13) * hole - F32(0.4) * loose - F32(0.10) * rim, 0, 1)
    near = np.exp(-in_ / (F32(0.30) + F32(1.2) * smear))
    field = _f(F32(-0.02) + F32(0.45) * smear + F32(0.12) * aged + F32(0.85) * fr(8, f, 9, 0.72) + F32(0.35) * area + (F32(0.30) + F32(0.35) * smear) * near
               + F32(0.34) * hollows - F32(1.8) * hollow)
    film = np.clip(F32(0.85) * smooth(0.44, 0.60, field) + F32(0.15) * smooth(0.1, 0.7, field), 0, 1)
    return {"height": _f(height / F32(7)), "id": np.where(stone > half, own, U32(0)).astype(U32), "piece": own, "brick": stone, "tone": _mix(lime, clay, stone),
            "core": core, "band": _f(band), "spots": _f(spots), "holes": _mix(np.maximum(hole, np.clip(loose, 0, 1)), hollows, stone), "chip": _f(broken * stone), "film": _f(film),
            "mottle": _mix(np.clip(half + F32(0.8) * mid, 0, 1), patch, stone), "speck": _mix(n1, speck, stone)}


def _between(lo, hi, x):
    """smooth, with borders that differ from brick to brick."""
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return _f(t * t * (F32(3) - F32(2) * t))
