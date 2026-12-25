"""numpy reference for cast_concrete (patina/tex/wgsl/pattern/cast_concrete.wgsl): concrete as it comes out of the form.

Lengths in u = size / 15 (2 mm if the largest blow holes are 3 cm across), heights in u too; the node returns height / size, so relief = size
is true to scale.

1. The skin: slow bulges, faint grain of the plywood, and patches where the skin is lost and the sand shows.
2. Joints between two pours: a hairline that comes and goes, broken out in stretches (``crumbled``, or the measured field ``broken``); the pour above
   stands a little proud of the one below, and grout leaked out under it.
3. Blow holes of all sizes, with every halving of the size four times as many (each size has its own lattice, half as wide as the one before), in
   swarms and round broken joints. None is round; the large ones are full of dirt.
4. Tie holes: a cone with the narrow hole of the tube in it, the rim chipped.
5. tone: fine grain everywhere, but clouds only in some places. Clouds of one size over the whole wall are what makes concrete look made up.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise, smooth

F32, U32 = np.float32, np.uint32


def ties_at(p) -> np.ndarray:
    """The tie holes as (x, y, 0, 0), tile fractions: the list in every cell of the grid."""
    nx, ny = p["repeat"]
    return np.array([((x + i) / nx, (y + j) / ny, 0, 0) for j in range(ny) for i in range(nx) for x, y in p["ties"]], np.float32)


def _draw(h, k):
    return rng.u01(rng.hash2(h, U32(k), U32(0)))


def cast_concrete(ctx, inputs, params):
    w, h = ctx.size
    W, H, one, half = F32(w), F32(h), F32(1), F32(0.5)
    p = {k: F32(v) for k, v in params.items() if isinstance(v, (float, np.floating))}
    joints, size = int(params["joints"]), p["size"]
    Un = F32(size / F32(15))
    s = rng.hash_seed(ctx.seed, params["seed"])
    Y, X = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    U, V = ((X + 0.5) / w).astype(F32), ((Y + 0.5) / h).astype(F32)
    ax, ay = X.astype(F32) + half, Y.astype(F32) + half

    def cells(c):
        return int(min(max(int(W * F32(15) / (size * F32(c)) + half), 2), 4096))

    def fr(k, c, o, gain, unit):
        return F32(unit) * noise(rng.hash_seed(s, U32(k)), U, V, cells(c), W, o, gain)

    def along(k, c):
        return F32(4.7) * noise(rng.hash_seed(s, U32(k)), U, np.full(U.shape, F32(0.37)), (max(cells(c), 3), 1), W, 1, 1.0)

    cloud, mid, fine, pix = fr(1, 500, 3, 0.5, 7.2), fr(2, 95, 5, 0.52, 7.9), fr(3, 15, 4, 0.7, 8.8), fr(4, 3, 2, 1.0, 6.5)
    e1, e2, zone = fr(5, 24, 3, 0.5, 7.2), fr(6, 24, 3, 0.5, 7.2), fr(7, 300, 5, 0.55, 8.2)
    sand = p["sandy"] * F32(2) * smooth(0.1, 1.5, zone + F32(0.35) * fine - F32(0.4) + F32(0.6) * p["sandy"])
    grains, ply = fr(8, 4.5, 2, 0.7, 6.5), smooth(-0.2, 1.8, fr(9, 300, 3, 0.5, 7.2))
    grain = F32(4.7) * noise(rng.hash_seed(s, U32(10)), U, V, (cells(5), cells(300)), W, 1, 1.0)
    face = (F32(1.5) * p["uneven"] * cloud + F32(0.4) * p["uneven"] * mid + p["rough"] * (F32(0.13) * fine + F32(0.07) * pix) + F32(0.04) * grain * ply
            + p["rough"] * sand * (F32(1.6) * smooth(0.8, 2.2, grains) - F32(0.7) - F32(0.8) * np.maximum(fine, -one) - F32(0.6) * np.abs(pix))).astype(F32)
    hole, dirt, tie, drip, upper = (np.zeros(U.shape, F32) for _ in range(5))
    close = F32(0)

    if joints > 0:
        gap = H / F32(joints)
        jm, jf, at = along(21, 45), along(22, 10), p["joint_at"]
        line = (at - np.floor(at * F32(joints)) / F32(joints)) * H + Un * (F32(1.6) * along(23, 160) + F32(0.8) * jf + F32(0.56) * e2)
        turns = ((ay - line) / gap).astype(F32)
        t = (turns - np.floor(turns)).astype(F32)
        y = (np.where(t > half, t - one, t) * gap / Un).astype(F32)
        broke = p["crumbled"] * F32(1.6) * smooth(0.5, 1.3, along(24, 260) + F32(0.4) * jm)
        if inputs.get("broken") is not None:
            broke = inputs["broken"].astype(F32)
        wide = np.clip(F32(0.75) + F32(0.9) * np.clip(jm, F32(-1.2), F32(2)) + broke * (F32(7.5) + F32(3) * jm + F32(1.9) * e1 + F32(1.4) * mid + F32(1.6) * fine), 0, 24).astype(F32)
        ya, b1 = np.abs(y), np.minimum(broke, one)
        w1, w2 = np.maximum(wide, max(F32(0.1), F32(0.8) / Un)), np.maximum(wide, max(F32(0.6), F32(0.6) / Un))      # thinner than a texel: a texel wide and fainter
        hole = (np.minimum(wide / w1, one) * np.power(np.clip(one - ya / w1, 0, 1), F32(0.6)) * (F32(1.6) + F32(0.75) * wide)
                * (one + F32(0.3) * b1 * np.clip(fine, F32(-1.5), F32(1.5))) * smooth(0.2, 0.8, wide)).astype(F32)
        q = ya / w2
        dirt = np.maximum(wide, F32(0.6)) / w2 * (one - smooth(0.55, 1.25, q)) * (F32(0.30) + F32(0.70) * smooth(0.0, 0.5, broke)) * smooth(0.3, 1.4, wide)
        drip = F32(0.6) * b1 * (one - smooth(0.5, 1.0, q)) * smooth(-0.6, 1.4, along(25, 30))
        over = one - smooth(-1.5, 1.5, y)
        upper = np.where(y < 0, t * over, t + (one - t) * over).astype(F32)
        face = face + F32(1.1) * upper - F32(1.3) * np.exp(-np.abs(y + F32(4)) / F32(9)) * smooth(0.4, 1.6, e1 + F32(0.8) * jm)
        face = face + F32(0.8) * np.exp(-np.maximum(y, F32(0)) / F32(30)) * smooth(-1.5, 1.5, y) * smooth(0.6, 1.6, mid)
        close = F32(1.6) * np.exp(-ya / F32(60)) + F32(22) * broke * np.exp(-ya / F32(15))

    dens = F32(0.08) * p["holes"] * np.exp(F32(0.9) * F32(7.2) * noise(rng.hash_seed(s, U32(30)), U, V, cells(300), W, 3, 0.5) * p["patchy"] * F32(2) - F32(0.4)) * (one + close)
    if inputs.get("density") is not None:
        dens = dens * F32(2) * inputs["density"].astype(F32)
    dens = dens.astype(F32)
    big = F32(7.5) * Un
    m = min(max(int(W / (F32(4) * big) + half), 3), 4096)
    for o in range(8):
        if big < 0.6 or m > 4096:
            break
        k = rng.hash_seed(s, U32(31 + o))
        x, yy = (U * F32(m)).astype(F32), (V * F32(m)).astype(F32)
        ix, iy = np.floor(x).astype(np.int64), np.floor(yy).astype(np.int64)
        for gy in (-1, 0, 1):
            for gx in (-1, 0, 1):
                c = rng.hash2(k, np.mod(ix + gx, m).astype(U32), np.mod(iy + gy, m).astype(U32))
                there = one - _draw(c, 0) / np.maximum(dens, F32(1e-6))
                r = big * np.exp2(-_draw(c, 1)) * np.minimum(one, np.sqrt(np.maximum(there, F32(1e-12)) / F32(0.2)))
                dx = (x - (ix + gx).astype(F32) - _draw(c, 2)) * W / F32(m)
                dy = (yy - (iy + gy).astype(F32) - _draw(c, 3)) * W / F32(m)
                on = (there > 0) & (dx * dx + dy * dy <= F32(4) * r * r)
                a = F32(3.1415927) * _draw(c, 4)
                co, si = np.cos(a).astype(F32), np.sin(a).astype(F32)
                qx, qy = co * dx + si * dy, (co * dy - si * dx) / (F32(0.65) + F32(0.35) * _draw(c, 5))
                e = np.sqrt(qx * qx + qy * qy) / r + F32(0.2) * e1
                deep = np.sqrt(np.maximum(one - e * e, F32(0))) * r / Un * (half + F32(0.45) * _draw(c, 6))
                dark = (one - smooth(0.2, 1.0, e)) * np.minimum(one, F32(0.35) + F32(0.09) * r / Un) * (half + half * _draw(c, 7))
                hole, dirt = np.where(on, np.maximum(hole, deep), hole).astype(F32), np.where(on, np.maximum(dirt, dark), dirt).astype(F32)
        big, m = big * half, m * 2

    T = half * p["tie_size"] / F32(15.5)
    for i, (px, py, _, _) in enumerate(ties_at(params) if T > 0 else ()):
        c = rng.hash2(rng.hash_seed(s, U32(41)), U32(i), U32(0))
        cx = F32(px) * W + F32(0.12) * p["tie_size"] * (_draw(c, 0) - half)
        cy = F32(py) * H + F32(0.12) * p["tie_size"] * (_draw(c, 1) - half)
        dx = ((np.mod(ax - cx + half * W, W) - half * W) / T).astype(F32)
        dy = ((np.mod(ay - cy + half * H, H) - half * H) / T).astype(F32)
        d2 = dx * dx + dy * dy
        on, r, d = d2 <= 900, F32(14.7) + F32(1.6) * _draw(c, 2), np.sqrt(d2)
        a = d + F32(0.56) * e1 + F32(0.4) * mid
        chip = (one - smooth(0.0, 6.0, a - r - F32(3) * np.clip(e2, F32(-1), F32(1.5)))) * smooth(-0.2, 1.2, e2) * F32(2.2)
        bx, by = dx - F32(3) * (_draw(c, 3) - half), dy - F32(3) * (_draw(c, 4) - half)
        b = np.sqrt(bx * bx + by * by) + F32(0.24) * e1
        cone = np.clip((r - a) / F32(4), 0, 1) * F32(15) + fine * np.clip(r - F32(4) - a, 0, 1) + np.clip((F32(5.5) - b) / F32(1.5), 0, 1) * F32(12)
        deep = np.where(a < r, np.maximum(chip, cone), chip)
        inside = one - smooth(r - F32(4), r + one, a)
        dark = np.maximum(inside * (F32(0.68) + F32(0.12) * np.clip(mid, -one, one) + F32(0.08) * fine), one - smooth(4.5, 6.5, b))
        weep = (one - smooth(F32(0.2) * r, r, d)) * _draw(c, 5)
        hole, tie, dirt, drip = (np.where(on, np.maximum(q, v), q).astype(F32) for q, v in ((hole, deep * T / Un), (tie, inside), (dirt, dark), (drip, weep)))

    cloudy = p["cloudy"] * F32(2)
    place = smooth(0.1, 1.3, fr(51, 420, 2, 0.5, 7.2) + F32(0.3) * mid)
    mark, speck = fr(52, 250, 6, 0.52, 7.5), fr(53, 9, 2, 0.5, 7.2)
    v = (F32(3.2) * fine + F32(2.8) * pix + cloudy * (F32(2) * cloud + place * (F32(3.4) * mid + F32(2) * e1) + F32(4.5) * smooth(1.0, 1.2, mark + F32(0.08) * fine)
                                                    - F32(4.5) * smooth(1.2, 1.4, F32(0.08) * fine - mark))
         + F32(1.3) * grain * ply + F32(1.6) * upper - F32(24) * smooth(2.1, 3.2, speck) + sand * (F32(5.5) * smooth(1.2, 2.2, grains) - F32(4.5)))
    return {"height": ((face - hole) / F32(15)).astype(F32), "tone": np.clip(half + F32(0.0135) * v, 0, 1).astype(F32), "holes": np.clip(dirt, 0, 1).astype(F32),
            "ties": tie.astype(F32), "drips": drip.astype(F32), "sand": np.clip(sand, 0, 1).astype(F32)}
