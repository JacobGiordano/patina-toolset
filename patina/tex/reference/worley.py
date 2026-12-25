"""numpy reference for worley (patina/tex/wgsl/noise/worley.wgsl).

One feature point per lattice cell (scale x scale cells per tile, shifted by the
stream's lattice offset), placed at the cell centre plus ``jitter`` times a
random offset in [-0.5, 0.5)^2. f1/f2 are the distances to the nearest and
second-nearest point over the 5 x 5 cells around the texel's cell (enough for
exact f1 with any jitter and exact f2 for euclid and chebyshev; manhattan f2
can very rarely come out slightly long). Cell indices wrap modulo scale.

Distances are in cells times a per-metric constant (euclid 1, manhattan 0.75,
chebyshev 1). Measured 99.9th percentiles in raw cells (jitter 1 / 0): f1
euclid 0.955 / 0.69, manhattan 1.27 / 0.98, chebyshev 0.85 / 0.50; f2 - f1
about 0.97-0.98 at jitter 0 for all three. 0.75 brings manhattan's f1 to
euclid's; chebyshev cannot be scaled up without its f2 - f1 at jitter 0
passing 1, so it stays as is. ``edge`` = f2 - f1: 0 on the cell borders.

``border`` (second pass, ``worley_border``): distance from the texel to the polygon outline of
its cell, i.e. the smallest distance to the perpendicular bisector between the nearest point
(nearest under the node's metric, so the same cell as ``id``) and each other point of the 5 x 5
search, clamped to [0, 1]. Exact for euclid; for manhattan and chebyshev the outline is the
straight-edged euclid polygon around the same point.

``stretch`` (whole number, 1 = square cells) with ``along`` ("y" or "x"): the lattice has
``scale`` cells across and ``max(1, round(scale / stretch))`` along that axis, so cells are about
``stretch`` times longer along it and the pattern still tiles. The Voronoi is taken in lattice
space (an affinely stretched diagram: elongated plates, wood checks, bark), so f1, f2 and edge are
lattice distances (cell widths across, cell lengths along: their contours are stretched too);
``border`` is the true distance to the outline in widths across: the bisector distance ``m . e /
|e|`` becomes ``m . e / |(e_x a_x, e_y a_y)|`` with a = 1 across and 1 / r along (r = cells
across / cells along), so a gap of border.smoothstep(0, g) is equally wide on every side.
With stretch 1 the old code path runs unchanged.

``bend`` (0 = straight borders): the coordinates move by 0.9 x bend x a fractal noise (scale cells per
tile, seven octaves, so down to the texel) cell widths per axis before anything is measured, which bends the
borders and the distances with them; ids and the wrap stay.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise as fractal_noise
from patina.tex.reference.value_noise import lattice_coord, lattice_offset

F32 = np.float32
U32 = np.uint32

METRICS = ("euclid", "manhattan", "chebyshev")
ID_SALT = 0x1D  # id = u01(hash3(s, cx, cy, ID_SALT))
SEARCH = 2      # cells searched on each side

# Upper bounds of the scaled f1 / f2 for any jitter (see worley_range). f1 <= the distance to
# the own cell's point (raw: euclid sqrt 2, manhattan 2, chebyshev 1); f2 <= the distance to the
# point of the nearer horizontal neighbour cell (raw: dx <= 1.5, dy <= 1: euclid 1.803,
# manhattan 2.5, chebyshev 1.5).
F1_MAX = {"euclid": 1.4143, "manhattan": 1.5, "chebyshev": 1.0}
F2_MAX = {"euclid": 1.8028, "manhattan": 1.875, "chebyshev": 1.5}


def metric_distance(dx, dy, metric: str):
    if metric == "euclid":
        return np.sqrt(dx * dx + dy * dy).astype(F32)
    if metric == "manhattan":
        return ((np.abs(dx) + np.abs(dy)) * F32(0.75)).astype(F32)
    return np.maximum(np.abs(dx), np.abs(dy)).astype(F32)


def stretch_counts(scale: int, stretch: int, along: str) -> tuple[int, int]:
    """(cells along x, cells along y) for a stretch along one axis."""
    n_along = max(1, int(round(scale / max(1, int(stretch)))))
    return (scale, n_along) if along == "y" else (n_along, scale)


def worley_at(s, U, V, f, jitter, metric: str):
    """(f1, f2, id) at lattice coordinates U, V (>= 0), period f cells (or (fx, fy))."""
    fx, fy = (f, f) if np.isscalar(f) else f
    jitter = F32(jitter)
    iu, iv = np.floor(U), np.floor(V)
    frx, fry = (U - iu).astype(F32), (V - iv).astype(F32)
    cx, cy = iu.astype(np.int64), iv.astype(np.int64)
    big = F32(1e9)
    f1 = np.full(U.shape, big, F32)
    f2 = np.full(U.shape, big, F32)
    ident = np.zeros(U.shape, F32)
    for dy in range(-SEARCH, SEARCH + 1):
        for dx in range(-SEARCH, SEARCH + 1):
            wx = ((cx + dx) % fx).astype(U32)
            wy = ((cy + dy) % fy).astype(U32)
            h = rng.hash2(s, wx, wy)
            jx = rng.u01(h)
            jy = rng.u01(rng.lowbias32(h))
            px = F32(dx) + F32(0.5) + jitter * (jx - F32(0.5))
            py = F32(dy) + F32(0.5) + jitter * (jy - F32(0.5))
            d = metric_distance((px - frx).astype(F32), (py - fry).astype(F32), metric)
            nearer = d < f1
            second = ~nearer & (d < f2)
            f2 = np.where(nearer, f1, np.where(second, d, f2))
            ident = np.where(nearer, rng.u01(rng.hash3(s, wx, wy, ID_SALT)), ident)
            f1 = np.where(nearer, d, f1)
    return f1.astype(F32), f2.astype(F32), ident.astype(F32)


def _point(s, cx, cy, dx, dy, f, jitter):
    fx, fy = (f, f) if np.isscalar(f) else f
    wx = ((cx + dx) % fx).astype(U32)
    wy = ((cy + dy) % fy).astype(U32)
    h = rng.hash2(s, wx, wy)
    jx = rng.u01(h)
    jy = rng.u01(rng.lowbias32(h))
    return (F32(dx) + F32(0.5) + jitter * (jx - F32(0.5))).astype(F32), \
        (F32(dy) + F32(0.5) + jitter * (jy - F32(0.5))).astype(F32)


def worley_border(s, U, V, f, jitter, metric: str, axy=None):
    """Distance to the own cell's polygon outline at lattice coordinates U, V (see module doc);
    axy = (a_x, a_y) for stretched cells, None for square ones."""
    jitter = F32(jitter)
    iu, iv = np.floor(U), np.floor(V)
    fx, fy = (U - iu).astype(F32), (V - iv).astype(F32)
    cx, cy = iu.astype(np.int64), iv.astype(np.int64)
    f1 = np.full(U.shape, F32(1e9), F32)
    p1x = np.zeros(U.shape, F32)
    p1y = np.zeros(U.shape, F32)
    k1 = np.zeros(U.shape, np.int32)
    for dy in range(-SEARCH, SEARCH + 1):
        for dx in range(-SEARCH, SEARCH + 1):
            px, py = _point(s, cx, cy, dx, dy, f, jitter)
            d = metric_distance((px - fx).astype(F32), (py - fy).astype(F32), metric)
            nearer = d < f1
            f1 = np.where(nearer, d, f1)
            p1x = np.where(nearer, px, p1x)
            p1y = np.where(nearer, py, p1y)
            k1 = np.where(nearer, (dy + 2) * 5 + (dx + 2), k1)
    b = np.full(U.shape, F32(1e9), F32)
    for dy in range(-SEARCH, SEARCH + 1):
        for dx in range(-SEARCH, SEARCH + 1):
            px, py = _point(s, cx, cy, dx, dy, f, jitter)
            ex, ey = (px - p1x).astype(F32), (py - p1y).astype(F32)
            ln = np.sqrt(ex * ex + ey * ey).astype(F32)
            ls = ln
            if axy is not None:
                sx, sy = (ex * F32(axy[0])).astype(F32), (ey * F32(axy[1])).astype(F32)
                ls = np.sqrt(sx * sx + sy * sy).astype(F32)
            mx = (F32(0.5) * (p1x + px) - fx).astype(F32)
            my = (F32(0.5) * (p1y + py) - fy).astype(F32)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = ((mx * ex + my * ey) / ls).astype(F32)
            ok = (k1 != (dy + 2) * 5 + (dx + 2)) & (ln >= F32(1e-6))
            b = np.where(ok, np.minimum(b, t), b)
    return np.clip(b, 0, 1).astype(F32)


def worley(ctx, inputs, params):
    w, h = ctx.size
    f = int(params["scale"])
    s = rng.hash_seed(ctx.seed, params["seed"])
    ox, oy = lattice_offset(s)
    fx, fy = stretch_counts(f, int(params.get("stretch", 1)), params.get("along", "y"))
    U, V = np.meshgrid(lattice_coord(w, fx, ox), lattice_coord(h, fy, oy), indexing="xy")
    if params["bend"] > 0:
        half, W = F32(0.5), F32(w)
        u, v = np.meshgrid(((np.arange(w, dtype=F32) + half) / F32(w)).astype(F32), ((np.arange(h, dtype=F32) + half) / F32(h)).astype(F32))
        amp = F32(F32(0.9) * F32(params["bend"]))
        U = (U + amp * fractal_noise(rng.hash_seed(s, 61), u, v, f, W, 7, 0.55) * F32(fx) / F32(f)).astype(F32)
        V = (V + amp * fractal_noise(rng.hash_seed(s, 62), u, v, f, W, 7, 0.55) * F32(fy) / F32(f)).astype(F32)
    if fx == fy:
        f1, f2, ident = worley_at(s, U, V, f, params["jitter"], params["metric"])
        border = worley_border(s, U, V, f, params["jitter"], params["metric"])
    else:
        r = F32(F32(max(fx, fy)) / F32(min(fx, fy)))
        inv = F32(F32(1.0) / r)
        axy = (F32(1.0), inv) if fy < fx else (inv, F32(1.0))
        f1, f2, ident = worley_at(s, U, V, (fx, fy), params["jitter"], params["metric"])
        border = worley_border(s, U, V, (fx, fy), params["jitter"], params["metric"], axy)
    return {"f1": f1, "f2": f2, "id": ident, "edge": (f2 - f1).astype(F32), "border": border}


def worley_range(params):
    m = params["metric"]
    return {"f1": (0.0, F1_MAX[m]), "f2": (0.0, F2_MAX[m]), "id": (0.0, 1.0),
            "edge": (0.0, F2_MAX[m]), "border": (0.0, 1.0)}
