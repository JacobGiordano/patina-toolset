"""numpy reference for fill_joints (patina/tex/wgsl/pattern/fill_joints*.wgsl): mortar between stones or bricks that have a height and an id.

Lengths in u = size / 11 (about 1 cm on a stone wall), heights in size / 176; the node takes and returns height / size.

The mortar is a rough surface of its own and so are the stones; the higher of the two shows. That alone makes the ragged border of a
real joint: low corners of the stones drown, high ones cut into it, and grains sit on the edge.

1. The bed: level by ``fill``, uneven at several sizes, trowel strokes along the courses, sand of all sizes that shows where the skin has
   weathered off (``sandy``), pits, and a net of hair cracks that is open in some stretches (``cracks``).
2. At the stones it sank and came away in some stretches (``shrunk``, a dark gap) and was pressed up in others, where it climbs the edge as
   a coat that thins out inwards and fills hollows first (``smear``). Between two stones it hangs hollow (``sag``), deeper where the joint is wider.
3. film: the lime that stayed on the faces, thickest at the joints.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.blur import blur_field
from patina.tex.reference.detail import pink
from patina.tex.reference.fractal import noise, smooth
from patina.tex.reference.jfa import seed_d2
from patina.tex.reference.stone_faces import lattice, nearest_two, outlines

F32, U32 = np.float32, np.uint32
G = F32(2.1)


def plan_numbers(p, width: int) -> dict:
    """f: noise cells of 16 u per tile; grains: cells of the coarsest sand; coarse: height of one such cell; level: of the mortar. u = size / 11."""
    u = max(p["size"], 1e-3) / 11.0
    grains = min(max(int(width / max(p["grain"], 1e-6) + 0.5), 8), 1024)
    return {"f": min(max(int(width / (16.0 * u) + 0.5), 1), 64), "grains": grains, "coarse": width / grains / u * 16.0, "level": 5.0 + 60.0 * (p["fill"] - 0.5)}


def _u(h, c):
    return rng.u01(rng.hash2(h, U32(c), U32(0)))


def _sand(key, x, y, n):
    """Domes of every size on a jittered lattice of n x n cells: (height in cells, number of the grain)."""
    fx, fy = np.floor(x), np.floor(y)
    ix, iy, fx, fy = fx.astype(np.int64), fy.astype(np.int64), (x - fx).astype(F32), (y - fy).astype(F32)
    top, own, cell = np.zeros(x.shape, F32), np.full(x.shape, F32(0.5)), lattice(key, n)
    for gy in (-1, 0, 1):
        for gx in (-1, 0, 1):
            h = cell(ix + gx, iy + gy)
            r = (F32(0.25) + F32(0.55) * _u(h, 2) * _u(h, 6)).astype(F32)
            dx, dy = (fx - (F32(gx) + _u(h, 0))).astype(F32), (fy - (F32(gy) + _u(h, 1))).astype(F32)
            q = (F32(1) - (dx * dx + dy * dy) / (r * r)).astype(F32)
            z = (np.sqrt(np.maximum(q, F32(0))) * r * F32(1.4)).astype(F32)
            better = (q > 0) & (z > top)
            top, own = np.where(better, z, top), np.where(better, _u(h, 5), own)
    return top, own


def _net(key, x, y, n):
    d1, d2, _, _ = nearest_two(x, y, lattice(key, n), lambda h: (_u(h, 0), _u(h, 1)), lambda h, dx, dy: dx)
    return (np.sqrt(d2) - np.sqrt(d1)).astype(F32)


def fill_joints(ctx, inputs, params):
    w, h = ctx.size
    W, one, half = F32(w), F32(1), F32(0.5)
    p = {k: F32(v) for k, v in params.items() if k != "seed"}
    plan = plan_numbers(params, w)
    f, grains, coarse, level = plan["f"], plan["grains"], F32(plan["coarse"]), F32(plan["level"])
    s = rng.hash_seed(ctx.seed, params["seed"])
    Un = F32(p["size"] / F32(11))
    Y, X = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    U, V = ((X + 0.5) / w).astype(F32), ((Y + 0.5) / h).astype(F32)
    pieces, given = np.asarray(inputs["id"], U32), inputs["height"].astype(F32)
    stone, coat = F32(176) * given, F32(176) * blur_field(given, params["size"] / 14.0)
    (ny, nx), _ = outlines(pieces, box=False)
    away = np.sqrt(seed_d2(ny, nx)[0].astype(F32))
    bd = np.where(nx < 0, F32(-40), np.where(pieces != 0, away + half, half - away) / Un).astype(F32)

    def fr(k, cells, o, g):
        return noise(rng.hash_seed(s, U32(k)), U, V, cells, W, o, g)

    w1, w2, w3, w4 = G * fr(1, f * 2, 3, 0.5), G * fr(2, f * 2, 3, 0.5), G * fr(3, f * 10, 4, 0.6), G * fr(4, f * 10, 4, 0.6)
    ml, mt, mf = G * fr(5, f, 3, 0.5), G * fr(6, f * 3, 4, 0.5), G * fr(7, f * 8, 6, 0.62)
    trowel, mg = G * fr(8, (f * 3, f * 9), 5, 0.6), pink(rng.hash_seed(s, U32(9)), U, V, grains, W)
    bare = p["sandy"] * F32(2) * smooth(-0.35, 0.45, G * fr(10, f * 2, 4, 0.5) + F32(0.3) * mf)
    jx, jy = half * fr(11, grains * 2, 2, 0.5), half * fr(12, grains * 2, 2, 0.5)
    m2 = int(grains * 2.7)
    g1, n1 = _sand(rng.hash_seed(s, U32(13)), (U * F32(grains) + jx).astype(F32), (V * F32(grains) + jy).astype(F32), grains)
    g2, n2 = _sand(rng.hash_seed(s, U32(14)), (U * F32(m2) + jx).astype(F32), (V * F32(m2) + jy).astype(F32), m2)
    nc = f * 2
    net = _net(rng.hash_seed(s, U32(15)), (U * F32(nc) + F32(0.16) * w1 + F32(0.06) * w3).astype(F32), (V * F32(nc) + F32(0.16) * w2 + F32(0.06) * w4).astype(F32), nc)
    crack = np.maximum(F32(0), one - net * (F32(38) + F32(26) * w4)) * smooth(
        F32(0.75) - F32(0.95) * p["cracks"], F32(1.15) - F32(0.95) * p["cracks"], F32(1.5) * fr(16, max(int(f * 1.25), 1), 2, 0.5) + F32(0.35))
    pit = smooth(0.42, 0.75, G * fr(17, f * 24, 3, 0.5)) * (F32(0.35) + F32(0.65) * np.minimum(bare, one))

    bed = (level + F32(7) * ml + F32(5) * mt + (F32(2.2) + F32(2) * bare) * mf + F32(2.5) * trowel
           + F32(0.4) * coarse * (bare * g1 + (F32(0.3) + F32(0.35) * bare) * g2) + F32(1.3) * mg - F32(5) * crack - F32(6) * pit)
    along = w1 + F32(0.7) * mt
    gone = smooth(0.0, 0.6, along - half + F32(0.4) * p["shrunk"])
    bed = bed - (F32(3.5) * (F32(0.4) + w3) + F32(16) * p["shrunk"] * gone) * np.exp(-np.maximum(F32(0), -bd) / F32(1.3))
    bed = bed - F32(16) * p["sag"] * (one - np.exp(-np.maximum(F32(0), -bd) / F32(1.4))) * (one + half * w2)
    lap = smooth(0.0, 0.6, F32(1.7) * p["smear"] - F32(0.9) - along + F32(0.35) * mf)
    bed = bed - F32(9) * np.clip(bd - F32(0.8) - F32(2.5) * lap, 0, 6)
    bed = np.maximum(bed, coat + F32(4) + F32(2) * mf + F32(0.8) * mg - F32(4.5) * np.maximum(bd, F32(0)) - F32(40) * (one - lap)).astype(F32)
    on = smooth(-1.2, 1.2, stone - bed + F32(1.5) * w3)
    height = np.maximum(stone, bed).astype(F32)
    shade = (F32(0.965) + F32(0.15) * mt + F32(0.16) * ml + F32(0.17) * mf + F32(0.13) * trowel - F32(0.22) * pit - F32(0.30) * crack - F32(0.05) * bare + F32(0.12) * mg
             + bare * F32(0.28) * (n1 - F32(0.6)) * smooth(0.05, 0.2, g1) + (F32(0.16) + F32(0.1) * bare) * (n2 - half) * smooth(0.05, 0.2, g2))
    shade = np.where(n1 > F32(0.90), shade * (one - F32(0.32) * smooth(0.15, 0.27, g1) * (half + half * smooth(-0.3, 0.3, mf))), shade)
    film = smooth(0.25, 0.95, F32(0.75) * G * fr(18, int(f * 5.33), 6, 0.62) + F32(0.45) * np.exp(-np.maximum(F32(0), bd) / F32(2.5))
                  - F32(0.03) * (stone - F32(24)) - F32(0.35) + F32(0.7) * p["film"]) * p["film"] * F32(1.2)

    e1 = np.clip(height - blur_field(height, params["size"] / 88.0), F32(-3), F32(5))
    e2 = np.clip(height - blur_field(height, params["size"] / 13.5), F32(-12), F32(6))
    q = one + F32(0.022) * e1 + F32(0.005) * e2
    return {"height": height / F32(176), "fill": bed / F32(176), "stone": on, "tone": np.clip(np.maximum(shade, F32(0.25)) * q - half, 0, 1).astype(F32),
            "film": np.clip(film, 0, 1) * on, "holes": np.clip(np.maximum(crack, pit), 0, 1) * (one - on)}
