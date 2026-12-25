"""numpy reference for brick_faces (patina/tex/wgsl/pattern/brick_faces*.wgsl): fired bricks, one by one, for bricks that any other node laid out
(layout, masonry, tiles, hex). An Id field goes in, 0 is no brick.

Lengths and heights in u = size / 6 (about 1 cm on a common brick, which is 6.5 cm high); the node returns height / size, so relief = size is true to
scale. 0 is the plane of the joints. Everything on a brick is drawn in its own frame, lengthwise, from numbers of its own.

1. Slivers go to the joint (or to the nearest brick, where bricks touch). Every texel then knows the nearest texel of an outline and where it lies in
   the box round its brick. The brick lies a little askew: the outline is looked up at a turned and shifted place.
2. The outline: a sharp arris with fine crumble, stretches of nicks. What is broken off is cut by sloping planes with a scooped, rough surface:
   some corners, on some bricks a piece out of one edge. Where such a plane lies below the face, the brick is broken (``chip``), so the
   border of a chip is where two rough surfaces meet and not a drawn line.
3. The face: stands out by its own amount, leans and bows; drag marks of the clay, dents, angular pits in groups, folds: lips that drop on one
   side and run out on the other. A share of the bricks (``spalled``) has lost some of its fired skin. Rough bricks are rough in all of it.
4. tone: brightness around 0.5: firing clouds and grain, darker in hollows, paler on high spots at two small sizes. The outline is left out of that,
   or every brick would get a pale rim.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.blur import blur_field
from patina.tex.reference.fractal import perlin, smooth
from patina.tex.reference.spatial import wrap_delta
from patina.tex.reference.stone_faces import FREE, outlines, tidy

F32, U32 = np.float32, np.uint32
G = F32(2.1)
SLIVER = 0.35             # a piece narrower than this (of size) is no brick


def _draw(key, k):
    return rng.u01(rng.hash2(key, U32(k), U32(77)))


def _u(h, c):
    return rng.u01(rng.hash2(h, U32(c), U32(0)))


def _ss(lo, hi, x):
    """smooth with borders that may be fields."""
    t = np.clip((x - lo) / (hi - lo), F32(0), F32(1))
    return (t * t * (F32(3) - F32(2) * t)).astype(F32)


def _noise(me, k, x, y, size, octaves, gain, U):
    """Fractal noise on the brick, about -1..1: features about ``size`` (a pair) wide and tall, u; what is finer than a texel (1 / U) fades out."""
    s = rng.hash_seed(me, U32(k))
    qx, qy = (x / F32(size[0])).astype(F32), (y / F32(size[1])).astype(F32)
    cx = (F32(0.8) * qx - F32(0.6) * qy + F32(9) * _draw(s, 1)).astype(F32)
    cy = (F32(0.6) * qx + F32(0.8) * qy + F32(9) * _draw(s, 2)).astype(F32)
    cell, amp, total, out = F32(min(size)) * U, F32(1), F32(0), np.zeros(x.shape, F32)
    for o in range(octaves):
        w = F32(np.clip(F32(2) - F32(2) / cell, 0, 1))
        if w <= 0:
            break
        out = (out + amp * w * perlin(rng.hash_seed(s, U32(o)), cx, cy, (FREE, FREE))).astype(F32)
        total, amp, cell = F32(total + amp), F32(amp * F32(gain)), F32(cell * F32(0.5))
        cx, cy = (F32(1.6) * cx - F32(1.2) * cy + F32(0.37)).astype(F32), (F32(1.2) * cx + F32(1.6) * cy + F32(0.37)).astype(F32)
    return (G * out / max(total, F32(1e-6))).astype(F32)


def _lattice(me, k, x, y, size):
    """(hash of a cell by its offset, place within the cell x, y) of a jittered lattice on the brick."""
    s = rng.hash_seed(me, U32(k))
    x, y = (x / F32(size[0]) + F32(9) * _draw(s, 1)).astype(F32), (y / F32(size[1]) + F32(9) * _draw(s, 2)).astype(F32)
    ix, iy = np.floor(x), np.floor(y)
    fx, fy, ix, iy = (x - ix).astype(F32), (y - iy).astype(F32), ix.astype(np.int64), iy.astype(np.int64)
    return (lambda gx, gy: rng.hash2(s, np.mod(ix + gx, FREE).astype(U32), np.mod(iy + gy, FREE).astype(U32))), fx, fy


def _scoop(me, k, x, y, size, tilt, bowl):
    """Broken clay: the lowest of many tilted hollows about ``size`` big, that meet in sharp ridges. About 0..1."""
    cell, fx, fy = _lattice(me, k, x, y, size)
    low, half = np.full(x.shape, F32(9)), F32(0.5)
    for gy in range(-2, 3):
        for gx in range(-2, 3):
            h = cell(gx, gy)
            dx, dy = (fx - (F32(gx) + _u(h, 0))).astype(F32), (fy - (F32(gy) + _u(h, 1))).astype(F32)
            r = (dx * dx + dy * dy).astype(F32)
            far = np.maximum(F32(0), r - F32(1.1))
            low = np.minimum(low, F32(0.9) * _u(h, 2) + F32(tilt) * (dx * (_u(h, 3) - half) + dy * (_u(h, 4) - half)) + F32(bowl) * r + F32(1.3) * far * far)
    return low.astype(F32)


def _pits(me, k, x, y, size, share, ragged):
    """Small angular holes: some cells of an irregular net fell out. share 0..1. How far inside of one, u; 0 = outside."""
    cell, fx, fy = _lattice(me, k, x, y, (size, size))
    near, bx, by, who = np.full(x.shape, F32(9)), np.zeros(x.shape, F32), np.zeros(x.shape, F32), np.zeros(x.shape, U32)
    for gy in (-1, 0, 1):
        for gx in (-1, 0, 1):
            h = cell(gx, gy)
            dx, dy = (F32(gx) + _u(h, 0) - fx).astype(F32), (F32(gy) + _u(h, 1) - fy).astype(F32)
            r = (dx * dx + dy * dy).astype(F32)
            m = r < near
            near, bx, by, who = np.where(m, r, near), np.where(m, dx, bx), np.where(m, dy, by), np.where(m, h, who)
    rim = np.full(x.shape, F32(9))
    for gy in range(-2, 3):
        for gx in range(-2, 3):
            h = cell(gx, gy)
            dx, dy = (F32(gx) + _u(h, 0) - fx).astype(F32), (F32(gy) + _u(h, 1) - fy).astype(F32)
            ax, ay = dx - bx, dy - by
            n = np.sqrt(ax * ax + ay * ay)
            other = h != who
            d = F32(0.5) * ((dx + bx) * ax + (dy + by) * ay) / np.where(other, np.maximum(n, F32(1e-12)), F32(1))
            rim = np.where(other, np.minimum(rim, d), rim)
    inside = np.maximum(rim * F32(size) - F32(0.12) - ragged, F32(0))
    return np.where((share > 0) & (_u(who, 2) < share), inside, F32(0)).astype(F32)


def brick_faces(ctx, inputs, params):
    w, h = ctx.size
    one, half, two = F32(1), F32(0.5), F32(2)
    p = {k: F32(v) for k, v in params.items() if k != "seed"}
    U = F32(p["size"] / F32(6))
    s = rng.hash_seed(ctx.seed, params["seed"])
    Y, X = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")

    pieces = np.asarray(inputs["id"], U32)
    _, reach = outlines(pieces)
    pieces = tidy(pieces, reach, SLIVER * params["size"], SLIVER * params["size"])
    (ny, nx), reach = outlines(pieces)

    gap = (pieces == 0) & (nx >= 0)
    ox, oy = np.where(gap, X - wrap_delta(X - nx, w), X), np.where(gap, Y - wrap_delta(Y - ny, h), Y)
    own = np.where(gap, pieces[np.maximum(ny, 0), np.maximum(nx, 0)], pieces).astype(U32)
    me = rng.hash_seed(rng.hash_seed(s, U32(9)), own)
    box = reach[np.mod(oy, h), np.mod(ox, w)]
    hx, hy = (half * (box[..., 0] + box[..., 2] + one) / U).astype(F32), (half * (box[..., 1] + box[..., 3] + one) / U).astype(F32)
    lx = ((half * (box[..., 0] - box[..., 2]) + (X - ox).astype(F32)) / U).astype(F32)
    ly = ((half * (box[..., 1] - box[..., 3]) + (Y - oy).astype(F32)) / U).astype(F32)

    def d(k):
        return _draw(me, k)

    lean = F32(0.018) * two * p["uneven"] * (d(1) - half) * np.minimum(one, F32(9) / np.maximum(hx, hy))
    ax = (X.astype(F32) + half + U * (lean * ly + F32(0.16) * p["uneven"] * (d(2) - half))).astype(F32)
    ay = (Y.astype(F32) + half + U * (lean * -lx + F32(0.16) * p["uneven"] * (d(3) - half))).astype(F32)
    tx, ty = np.floor(ax).astype(np.int64), np.floor(ay).astype(np.int64)
    mx, my = np.mod(tx, w), np.mod(ty, h)
    qx, qy = nx[my, mx], ny[my, mx]
    vx = wrap_delta(mx - qx, w).astype(F32) + ax - tx.astype(F32) - half
    vy = wrap_delta(my - qy, h).astype(F32) + ay - ty.astype(F32) - half
    away = np.sqrt(vx * vx + vy * vy).astype(F32)
    side = np.where(qx >= 0, np.where(pieces[my, mx] == own, away + half, half - away) / U, F32(40))
    side = (side - half * p["joint"] / U - F32(0.16) * d(4)).astype(F32)
    turn = hy > F32(1.3) * hx
    x, y = np.where(turn, ly, lx), np.where(turn, -lx, ly)

    def n(k, sx, sy, octaves, gain, px=x, py=y):
        return _noise(me, k, px, py, (sx, sy), octaves, gain, U)

    # 1. the outline
    torn = F32(0.35) + F32(0.65) * min(one, p["chips"] + p["rough"])
    side = (side + torn * (F32(0.10) * n(20, 2.6, 2.6, 3, 0.5) + F32(0.09) * n(21, 0.5, 0.5, 5, 0.65))).astype(F32)
    ex, ey = wrap_delta(X - nx, w).astype(F32), wrap_delta(Y - ny, h).astype(F32)
    drawn = np.sqrt(ex * ex + ey * ey).astype(F32)
    side = np.where(nx >= 0, np.minimum(side, (np.where(gap, half - drawn, drawn + half) - half * p["joint"]) / U + F32(0.08)), side).astype(F32)      # no brick lies over the mortar
    ragged = n(22, 1.3, 1.3, 5, 0.6)
    cut = np.full(x.shape, F32(9))
    for c in range(4):
        big = two * p["chips"] * np.power(d(30 + c), F32(5))
        slant = F32(0.45) + F32(0.7) * d(34 + c)
        to_x, to_y = hx - lx * F32(1 if c >= 2 else -1), hy - ly * F32(1 if c % 2 == 1 else -1)
        plane = F32(0.10) + F32(0.9) * (to_x * np.sin(slant) + to_y * np.cos(slant) - F32(1.7) * big + F32(0.3) * ragged)
        cut = np.where(big > F32(0.12), np.minimum(cut, plane), cut).astype(F32)
    along, up = F32(1.7) * (d(15) - half), d(16) < F32(0.7) * hx / (hx + hy) + F32(0.15)
    end = np.where(d(17) < half, one, -one)
    cx, cy = lx - np.where(up, along, end) * hx, ly - np.where(up, end, along) * hy
    r = np.minimum(F32(0.7) + F32(2.2) * d(18) * d(18), F32(0.8) * np.minimum(hx, hy))
    ex, ey = np.where(up, cy, cx) / F32(0.8), np.where(up, cx, cy) / F32(1.7)
    bite = F32(0.10) + F32(0.6) * (np.sqrt(ex * ex + ey * ey) - r + F32(0.45) * ragged)
    cut = np.where(d(14) < F32(0.7) * p["chips"], np.minimum(cut, bite), cut).astype(F32)
    nick = smooth(0.22, 0.5, n(23, 3.2, 2.2, 4, 0.55)) * (F32(0.25) + F32(0.9) * d(5)) * two * p["chips"]
    broken = one - smooth(-0.04, 0.1, side - F32(0.95) * nick + F32(0.2) * torn * n(24, 0.7, 0.7, 4, 0.6))

    # 2. the face
    bad = F32(0.3) + F32(0.9) * np.power(d(6), F32(1.6))
    rough = bad * two * p["rough"]
    face = F32(0.42) * two * p["uneven"] * (d(7) - half) + two * p["uneven"] * (
        F32(0.18) * (d(8) - half) * lx / np.maximum(hx, one) * np.minimum(one, hx / F32(6)) + F32(0.3) * (d(9) - half) * ly / np.maximum(hy, one))
    drag = n(26, 2.4, 0.6, 4, 0.55, px=(x + F32(1.6) * (d(49) - half) * y).astype(F32))
    fine = n(27, 0.6, 0.45, 6, 0.75)
    face = face + (F32(0.10) + F32(0.40) * d(19) * d(19)) * n(25, 6.0, 3.0, 3, 0.5) + F32(0.06) * rough * drag + (F32(0.02) + F32(0.04) * rough) * fine
    dent = np.minimum(rough, F32(1.6)) * smooth(0.3, 0.7, n(28, 1.5, 0.9, 4, 0.5))
    face = face - F32(0.16) * dent
    gather = smooth(0.05, 0.5, n(29, 4.0, 2.5, 4, 0.5))
    hole = _pits(me, 40, x, y, 0.55, two * p["rough"] * (F32(0.02) + F32(0.35) * gather * d(10)), F32(0.11) * n(41, 0.45, 0.45, 6, 0.62))
    pit = smooth(0.0, 0.10, hole)
    face = face - (np.minimum(F32(1.6) * hole, F32(0.20)) * (F32(0.8) + half * fine) + F32(0.03) * pit)
    lap = n(42, 5.0, 1.6, 4, 0.5, py=(F32(1.6) * y + F32(0.25) * x * (d(11) - half)).astype(F32)) - F32(0.08) + F32(0.04) * fine
    open_ = smooth(-0.35, 0.45, n(48, 1.6, 1.6, 3, 0.5))
    folded = smooth(-0.1, 0.3, n(43, 5.0, 3.0, 3, 0.5) + F32(1.2) * (p["cracks"] - half)) * min(one, F32(4) * p["cracks"]) * open_
    lip = folded * smooth(-0.02, 0.0, lap) * np.exp(-np.maximum(lap, F32(0)) / F32(0.16))
    fold = folded * smooth(-0.025, 0.0, lap) * (one - _ss(F32(0.02), F32(0.03) + F32(0.05) * open_, lap))
    face = (face - bad * (F32(0.16) * lip + F32(0.08) * fold)).astype(F32)

    # 3. what broke
    grit = n(44, 0.4, 0.4, 5, 0.75)
    blown = np.where(d(12) < p["spalled"], smooth(0.0, 0.07, n(45, 7.0, 4.0, 6, 0.6) + F32(0.55) * d(13) - F32(0.62) + F32(0.3) * p["spalled"]), F32(0))
    face = face - blown * (F32(0.2) + F32(0.16) * _scoop(me, 46, x, y, (2.2, 1.4), 1.6, 0.6) + F32(0.06) * grit)
    rock = _scoop(me, 47, x, y, (1.4, 1.0), 1.7, 0.7)
    opened = (broken > 0) | (cut < 3)
    chipped = face + (np.minimum(face, F32(0.4) * face + F32(0.3) * rock - F32(0.47) + F32(0.1) * grit) - face) * broken
    floor = cut + F32(0.45) * (rock - F32(0.45)) + F32(0.08) * grit
    broken = np.where(opened, np.maximum(broken, smooth(0.0, 0.08, chipped - floor)), broken)
    face = np.where(opened, np.minimum(chipped, floor), face)
    broken = np.maximum(broken, F32(0.8) * blown)
    e = one - np.clip(side / (F32(0.17) + F32(1.3) * p["worn"]), 0, 1)
    face = (face - (F32(0.16) + F32(0.7) * p["worn"]) * e * e).astype(F32)
    height = np.maximum(F32(1.7) * p["proud"] + face + F32(9) * np.minimum(side, F32(0)), F32(-2)).astype(F32)

    # 4. light and dark
    shade = (one + F32(0.16) * n(50, 5.0, 3.0, 6, 0.62) + F32(0.06) * drag + F32(0.10) * fine - F32(0.10) * dent - F32(0.35) * pit - F32(0.35) * fold).astype(F32)
    holes = np.clip(np.maximum(pit, fold), 0, 1)
    none = own == 0
    height, shade, holes, side, face, broken = (np.where(none, F32(c), v).astype(F32) for v, c in (
        (height, -2), (shade, 1), (holes, 0), (side, -9), (face, 0), (broken, 0)))
    q = np.clip(F32(1.6) * (face - blur_field(face, params["size"] / 40.0)) + half * (face - blur_field(face, params["size"] / 9.6)), F32(-0.30), F32(0.25))
    return {"height": (height / F32(6)).astype(F32), "id": np.where(side > 0, own, U32(0)).astype(U32), "piece": own,
            "tone": np.clip(np.maximum(shade, F32(0.25)) * (one + q) - half, 0, 1).astype(F32), "holes": holes,
            "edge": np.clip(one - side / F32(1.5), 0, 1).astype(F32), "chip": broken}
