"""numpy reference for stone_faces (patina/tex/wgsl/pattern/stone_faces.wgsl and stone_*.wgsl): broken stone, piece by piece, for pieces that
any other node laid out (layout, masonry, hex, tiles). An Id field goes in, 0 is no piece.

Lengths in u = size / 11 (about 1 cm on a stone wall), heights in size / 176; the node returns height / size, so relief = size is true to scale.
0 is the plane of the joints.

1. Crumbs (slivers and stray texels) go to the nearest real piece. Every texel then knows the nearest texel of an outline, and so how far
   it lies inside or outside of the nearest piece, and where it lies in the box round that piece.
2. The outline is looked up at a place that noise pushes about (``ragged``), and it breaks along the planes of the face: a stone ends where a
   piece of it broke off, not on a drawn line. It is steep in some places and slopes in others, so some edges throw a shadow and others do not.
3. The face, each stone its own: it stands out by its own amount and leans (``proud``, ``uneven``); broken planes of three sizes, each at its own height and
   tilt with a step between them, crisp here and worn there; ridges; grain down to the texel. ``layered`` stones have flat planes and beds, hard and
   soft, that split open in places; ``pitted`` ones have eaten hollows; hairline cracks.
4. tone: brightness around 0.5: every plane, bed and grain has a shade of its own, hollows are darker and high spots paler at two small sizes.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.blur import blur_field
from patina.tex.reference.detail import hairline, pink
from patina.tex.reference.fractal import noise, perlin, smooth
from patina.tex.reference.jfa import jfa_seeds
from patina.tex.reference.masonry import box_steps
from patina.tex.reference.spatial import roll_get, wrap_delta

F32, U32 = np.float32, np.uint32
G = F32(2.1)
FREE = 16384
CRUMB_SIZE = 0.2          # a piece shorter than this (of size) is no stone


def cells(size: float, width: int) -> tuple[int, int]:
    """Noise cells per tile for features of 8 u and 7 u; u = size / 11 (texels)."""
    u = max(size, 1e-3) / 11.0
    return (min(max(int(width / (8.0 * u) + 0.5), 2), 256), min(max(int(width / (7.0 * u) + 0.5), 2), 256))


def outlines(pieces, box=True):
    """((y, x) of the nearest texel along an outline, -1 = none; reach of each piece to the left, up, right and down)."""
    ident = np.asarray(pieces, U32)
    h, w = ident.shape
    edge = np.zeros(ident.shape, bool)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        edge |= roll_get(ident, dy, dx) != ident
    near = jfa_seeds((edge & (ident != 0)).astype(F32), "on")
    reach = np.zeros(ident.shape + (4,), F32)
    for step in box_steps(max(w, h)) if box else ():
        new = reach
        for dy in (-step, 0, step):
            for dx in (-step, 0, step):
                if dx or dy:
                    same = roll_get(ident, dy, dx) == ident
                    new = np.where(same[..., None], np.maximum(new, roll_get(reach, dy, dx) + np.array([-dx, -dy, dx, dy], F32)), new)
        reach = np.minimum(new, np.array([w, h, w, h], F32)).astype(F32)
    return near, reach


def tidy(pieces, reach, smallest: float, narrowest: float = 0.0):
    """The ids without the crumbs: those go to the nearest real piece (or gap)."""
    w, h = reach[..., 0] + reach[..., 2] + F32(1), reach[..., 1] + reach[..., 3] + F32(1)
    keep = (pieces == 0) | ((np.maximum(w, h) >= F32(smallest)) & (np.minimum(w, h) >= F32(narrowest)))
    ny, nx = jfa_seeds(keep.astype(F32), "on")
    return np.where(keep | (nx < 0), pieces, pieces[np.maximum(ny, 0), np.maximum(nx, 0)]).astype(U32)


def _draw(key, k):
    return rng.u01(rng.hash2(key, U32(k), U32(77)))


def _u(h, c):
    return rng.u01(rng.hash2(h, U32(c), U32(0)))


def _turned(key, x, y, octaves, gain, cell, ridge=False):
    """Noise in the frame of a piece, the grid turned from octave to octave. ridge: sharp crests, about -0.4..0.6."""
    size, amp, total, out = np.asarray(cell, F32), F32(1), F32(0), np.zeros(x.shape, F32)
    for o in range(octaves):
        w = np.clip(F32(2) - F32(2) / size, 0, 1)
        v = perlin(rng.hash_seed(key, U32(o)), x, y, (FREE, FREE))
        out = (out + amp * w * ((F32(0.6) - F32(3) * np.abs(v)) if ridge else v)).astype(F32)
        total, amp, size = F32(total + amp), F32(amp * F32(gain)), size * F32(0.5)
        x, y = (F32(1.6) * x - F32(1.2) * y + F32(0.37)).astype(F32), (F32(1.2) * x + F32(1.6) * y + F32(0.37)).astype(F32)
    return ((F32(1) if ridge else G) * out / total).astype(F32)


def nearest_two(x, y, cell, first, second):
    """The two nearest points of a jittered lattice: their distances squared and their values. cell(ix, iy) -> (hash, point within the
    cell x, y); value(hash, dx, dy). ``first``: how the point lies, ``second``: its values, as a stack."""
    fx, fy = np.floor(x), np.floor(y)
    ix, iy, fx, fy = fx.astype(np.int64), fy.astype(np.int64), (x - fx).astype(F32), (y - fy).astype(F32)
    d1, d2 = np.full(x.shape, F32(9)), np.full(x.shape, F32(9))
    a = b = None
    for gy in (-1, 0, 1):
        for gx in (-1, 0, 1):
            h = cell(ix + gx, iy + gy)
            px, py = first(h)
            dx, dy = (fx - (F32(gx) + px)).astype(F32), (fy - (F32(gy) + py)).astype(F32)
            r = (dx * dx + dy * dy).astype(F32)
            v = second(h, dx, dy)
            if a is None:
                a, b = np.zeros_like(v), np.zeros_like(v)
            one, two = r < d1, (r >= d1) & (r < d2)
            b = np.where(one, a, np.where(two, v, b))
            d2 = np.where(one, d1, np.where(two, r, d2))
            a, d1 = np.where(one, v, a), np.where(one, r, d1)
    return d1, d2, a, b


def lattice(key, n):
    return lambda ix, iy: rng.hash2(key, np.mod(ix, n).astype(U32), np.mod(iy, n).astype(U32))


def _planes(key, x, y, tilt, crisp):
    """Broken planes: the nearest point of a jittered lattice owns a plane at its own height and tilt, with a step between two of them, as
    crisp as ``crisp`` says (cells). (height, shade), about -0.5..0.5, without a jump."""
    half = F32(0.5)
    d1, d2, a, b = nearest_two(x, y, lattice(key, FREE), lambda h: (_u(h, 0), _u(h, 1)), lambda h, dx, dy: np.stack(
        [_u(h, 2) - half + F32(2) * F32(tilt) * (dx * (_u(h, 3) - half) + dy * (_u(h, 4) - half)), _u(h, 5) - half]).astype(F32))
    t = half + half * _smooth_to(crisp, np.sqrt(d2) - np.sqrt(d1))
    v = b + (a - b) * t
    return v[0], v[1]


def _smooth_to(hi, x):
    t = np.clip(x / hi, F32(0), F32(1))
    return (t * t * (F32(3) - F32(2) * t)).astype(F32)


def _minerals(key, U, V, n, W):
    """The minerals a stone is made of: grains of three sizes, each pale or dark in its own way."""
    out = np.zeros(U.shape, F32)
    for o in range(3):
        m = n >> o
        w = F32(np.clip(F32(2) - F32(1.3) * F32(m) / W, 0, 1))
        k = rng.hash_seed(key, U32(o))
        x = (U * F32(m) + F32(0.8) * noise(rng.hash_seed(k, U32(1)), U, V, m, W, 1, 0.5)).astype(F32)
        y = (V * F32(m) + F32(0.8) * noise(rng.hash_seed(k, U32(2)), U, V, m, W, 1, 0.5)).astype(F32)
        d1, d2, a, b = nearest_two(x, y, lattice(k, m), lambda h: (_u(h, 0), _u(h, 1)), lambda h, dx, dy: _u(h, 5))
        t = F32(0.5) + F32(0.5) * smooth(0.0, 0.25, np.sqrt(d2) - np.sqrt(d1))
        v = b + (a - b) * t - F32(0.5)
        out = (out + w * v * (F32(0.5) + F32(2) * v * v) * F32(1.2)).astype(F32)
    return out


def stone_faces(ctx, inputs, params):
    w, h = ctx.size
    W, one, half = F32(w), F32(1), F32(0.5)
    p = {k: F32(v) for k, v in params.items() if k != "seed"}
    Un = F32(p["size"] / F32(11))
    f8, f7 = cells(params["size"], w)
    s = rng.hash_seed(ctx.seed, params["seed"])
    Y, X = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    U, V = ((X + 0.5) / w).astype(F32), ((Y + 0.5) / h).astype(F32)

    pieces = np.asarray(inputs["id"], U32)
    _, reach = outlines(pieces)
    pieces = tidy(pieces, reach, CRUMB_SIZE * params["size"])
    (ny, nx), reach = outlines(pieces)

    def fr(k, f, o, g, key=s):
        return noise(rng.hash_seed(key, U32(k)), U, V, f, W, o, g)

    w1, w2 = G * fr(1, f8, 3, 0.5), G * fr(2, f8, 3, 0.5)
    w3, w4 = G * fr(3, f8 * 5, 4, 0.6), G * fr(4, f8 * 5, 4, 0.6)
    r = p["ragged"] * Un
    ax = (X.astype(F32) + half + r * (F32(0.9) * w1 + F32(0.45) * w3)).astype(F32)
    ay = (Y.astype(F32) + half + r * (F32(0.9) * w2 + F32(0.45) * w4)).astype(F32)
    tx, ty = np.floor(ax).astype(np.int64), np.floor(ay).astype(np.int64)
    mx, my = np.mod(tx, w), np.mod(ty, h)
    qx, qy, own = nx[my, mx], ny[my, mx], pieces[my, mx]
    some = qx >= 0
    dx, dy = wrap_delta(mx - qx, w), wrap_delta(my - qy, h)
    vx, vy = dx.astype(F32) + ax - tx.astype(F32) - half, dy.astype(F32) + ay - ty.astype(F32) - half
    away = np.sqrt(vx * vx + vy * vy).astype(F32)
    out_of = some & (own == 0)
    bd = np.where(some, np.where(out_of, half - away, away + half), F32(40) * Un)
    ox, oy = np.where(out_of, tx - dx, tx), np.where(out_of, ty - dy, ty)
    own = np.where(out_of, pieces[np.maximum(qy, 0), np.maximum(qx, 0)], own).astype(U32)
    bd = ((bd - half * p["joint"]) / Un).astype(F32)

    box = reach[np.mod(oy, h), np.mod(ox, w)]
    hx, hy = half * (box[..., 0] + box[..., 2] + one) / Un, half * (box[..., 1] + box[..., 3] + one) / Un
    lx = ((half * (box[..., 0] - box[..., 2]) + (X - ox).astype(F32)) / Un).astype(F32)
    ly = ((half * (box[..., 1] - box[..., 3]) + (Y - oy).astype(F32)) / Un).astype(F32)
    key = rng.hash_seed(rng.hash_seed(s, U32(9)), own)

    lay = smooth(-0.12, 0.12, p["layered"] * F32(1.24) - F32(0.12) - _draw(key, 1)) * (F32(0.65) + F32(0.35) * _draw(key, 2))
    if inputs.get("bedding") is not None:
        lay = np.clip(inputs["bedding"].astype(F32), 0, 1)
    pit = smooth(-0.12, 0.12, p["pitted"] * F32(1.24) - F32(0.12) - _draw(key, 3)) * (half + half * _draw(key, 4))
    hi = F32(48) * p["proud"] * (one + F32(1.1) * p["uneven"] * (_draw(key, 5) - half))
    hi = hi * np.clip(half + F32(0.09) * np.minimum(hx, hy), half, one)
    if inputs.get("out") is not None:
        hi = F32(96) * p["proud"] * inputs["out"].astype(F32)
    lean = F32(14) * p["uneven"] * (lx / np.maximum(hx, one) * (_draw(key, 6) - half) + ly / np.maximum(hy, one) * (_draw(key, 7) - half))
    turn = F32(0.9) * (_draw(key, 8) - half) * (one - F32(0.75) * lay) + np.where(hy > F32(1.7) * hx, F32(1.5707963), F32(0))
    co, si = np.cos(turn).astype(F32), np.sin(turn).astype(F32)
    x, y = (co * lx + si * ly).astype(F32), (co * ly - si * lx).astype(F32)

    q1, q2 = G * fr(11, f7, 4, 0.5, key), G * fr(12, f7, 4, 0.5, key)
    q3, q4 = F32(1.5) * fr(13, f8 * 10, 1, 0.5, key), F32(1.5) * fr(14, f8 * 10, 1, 0.5, key)
    flat = (one + F32(1.4) * lay).astype(F32)
    crisp = (F32(0.04) + F32(0.22) * smooth(-0.3, 0.6, w2 + half * w3) + F32(0.3) * p["worn"]).astype(F32)

    def planes(k, big, small, scale, tilt, sharp):
        px = (x + F32(big) * q1 + F32(small) * q3) / F32(scale)
        py = (y + F32(big) * q2 + F32(small) * q4) / F32(scale) * flat
        return _planes(rng.hash_seed(key, U32(k)), px.astype(F32), py.astype(F32), tilt, sharp)

    fa, sa = planes(21, 2.2, 0.0, 11.0, 1.0, crisp)
    fb, sb = planes(22, 1.2, 0.3, 4.0, 1.2, crisp)
    fc, sc = planes(23, 0.0, 0.35, 1.3, 1.3, F32(0.10) + crisp)

    z = (y * F32(0.48) + F32(1.5) * _turned(rng.hash_seed(key, U32(31)), x / F32(11), y / F32(8), 4, 0.5, F32(8) * Un)
         + F32(0.18) * _turned(rng.hash_seed(key, U32(32)), x * F32(0.9), y * F32(2), 1, 0.5, half * Un)).astype(F32)
    j = np.floor(z)
    e = (z - j).astype(F32)
    ka = rng.hash_seed(key, U32(33))
    la = rng.u01(rng.hash2(ka, np.mod(j.astype(np.int64), FREE).astype(U32), U32(0)))
    lb = rng.u01(rng.hash2(ka, np.mod(j.astype(np.int64) + 1, FREE).astype(U32), U32(0)))
    step = la + (lb - la) * smooth(0.80, 1.0, e)
    slit = np.exp(-np.abs(e - F32(0.9)) * F32(18)) * smooth(-0.2, 0.5, F32(1.5) * perlin(rng.hash_seed(key, U32(34)), x / F32(5), (j * F32(3.7) + half).astype(F32), (FREE, FREE)))
    fine = _turned(rng.hash_seed(key, U32(35)), x * F32(0.476) + F32(0.4) * q3, y * F32(1.15) + F32(0.4) * q4, 5, 0.6, F32(0.87) * Un)
    slit = np.where(lay > 0, slit, F32(0)).astype(F32)
    beds = lay * (F32(19) * (step - half - F32(0.35) * slit) + F32(4) * fine)
    bed_shade = lay * (F32(0.42) * (step - half) * (one - F32(0.3) * e) + F32(0.15) * fine)

    md = G * fr(41, int(f8 * 3.64 + 0.5), 6, 0.6, key)
    rd = _turned(rng.hash_seed(key, U32(42)), x / F32(5), y / F32(5) * flat, 4, 0.5, F32(5) * Un / flat, ridge=True)
    fi = F32(0.75) * pink(rng.hash_seed(key, U32(43)), U, V, f8 * 16, W)
    mineral = _minerals(rng.hash_seed(key, U32(48)), U, V, f8 * 40, W)
    cr = _turned(rng.hash_seed(key, U32(44)), x * F32(2.2), y * F32(2.2), 3, 0.5, Un / F32(2.2), ridge=True)
    hollow = pit * smooth(0.12, 0.70, G * fr(45, int(f8 * 2.8 + 0.5), 6, 0.62, key) + F32(0.525) * fr(46, f7, 1, 0.5, key))
    crack = hairline(rng.hash_seed(key, U32(47)), U + F32(0.35) * Un / W * q3, V + F32(0.35) * Un / W * q4, f8,
                     p["cracks"] * (F32(0.4) + F32(0.6) * _draw(key, 9)), F32(0.09) * Un, W)
    grit = p["rough"] * F32(2) * np.maximum(smooth(-0.4, 0.4, q2 + F32(0.8) * sb + F32(0.4) * md), F32(0.6) * pit)
    big, calm = p["broken"] * F32(1.6667), one - F32(0.6) * p["worn"]

    own_size = np.clip(np.minimum(hx, hy) / F32(10), F32(0.3), one)          # a small stone has no deep planes, or it would lie half under the mortar
    face = (hi + lean + F32(7) * q1 + big * own_size * ((F32(32) - F32(14) * lay) * fa + (F32(13) - F32(3) * lay) * fb) + (F32(1.5) + (F32(3) + F32(2) * pit) * grit) * fc
            + (F32(1.5) + F32(3.5) * grit) * md + F32(2.2) * rd + calm * (F32(0.7) + F32(1.5) * grit) * fi + beds - F32(11) * hollow - F32(7) * crack
            + calm * (half + F32(1.2) * grit) * cr).astype(F32)
    slope = (F32(12) + F32(44) * smooth(-0.45, 0.35, w1 + F32(0.8) * q2)) * (one - F32(0.7) * p["worn"])
    rim = (F32(5) + slope * (bd + F32(0.3) + min(big, F32(1.4)) * F32(0.55) * (fb + F32(0.4) * fc)) + F32(2) * md).astype(F32)
    k = F32(2.5) + F32(14) * p["worn"]
    e = np.maximum(F32(0), one - np.abs(face - rim) / k)
    height = np.maximum(np.minimum(face, rim) - F32(0.25) * k * e * e, F32(-60)).astype(F32)
    m10 = _draw(key, 10)
    shade = (F32(0.94) + F32(0.20) * q1 + F32(0.18) * sa + F32(0.27) * sb + F32(0.17) * sc + F32(0.21) * md + F32(0.25) * fi + (F32(0.08) + F32(0.26) * m10 * m10) * mineral
             + F32(0.12) * cr - F32(0.45) * crack + bed_shade - F32(0.30) * hollow).astype(F32)
    hole = np.clip(np.maximum(crack, np.maximum(hollow, lay * slit)), 0, 1)
    none = own == 0
    height, shade, hole, bd = (np.where(none, F32(c), v).astype(F32) for v, c in ((height, -60), (shade, 1), (hole, 0), (bd, -8)))

    top = np.maximum(height, F32(0)).astype(F32)
    e1 = np.clip(top - blur_field(top, params["size"] / 88.0), F32(-5), F32(6))
    e2 = np.clip(top - blur_field(top, params["size"] / 13.5), F32(-14), F32(14))
    q = one + F32(0.045) * e1 + F32(0.011) * e2
    return {"height": (height / F32(176)).astype(F32), "id": np.where(bd > 0, own, U32(0)).astype(U32), "piece": own,
            "tone": np.clip(np.maximum(shade, F32(0.25)) * q - half, 0, 1).astype(F32), "holes": hole,
            "edge": np.clip(one - bd / F32(2.75), 0, 1).astype(F32)}
