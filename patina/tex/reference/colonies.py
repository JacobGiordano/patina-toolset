"""numpy reference for the colonies node (patina/tex/wgsl/pattern/colonies_field.wgsl and
pattern/patch_edge.wgsl). Also home of the helpers seep shares (edge noise, edge pass).

Natural patches that grow, merge and have broken edges: lichen, verdigris, salt crust, rust
bloom, paint peel, lost granules, puddles. All distances in tile widths unless noted.

Pass 1, field (one texel at a time):

- Colonies sit on ``levels`` jittered grids. Level L has ``n0 * 2^L`` cells per tile edge,
  ``n0 = max(1, floor(1 / (2.4 size)))``, so each level holds four times as many colonies as the
  one above at half the radius: many small, few large. Jitter is quantised to 1/256 of a cell
  and the density texel under a point is picked with integer math, so keep decisions match across
  devices. ``amount_terms``: a candidate is kept with probability ``keep = min(1, 2 amount)``
  times the density read at its centre; above amount 0.5 the threshold ``T`` drops instead
  (``T = 0.35 (1 - 0.9 (2 amount - 1))``), so colonies widen and merge. Radius
  ``size * 0.5^L * (0.5 + 0.5 u)``.
- With density bound, a pre-pass (``colony_centres``, pattern/colonies_centres.wgsl) places each
  centre inside its cell in proportion to density: 16 x 16 jittered sub-samples per cell (on the
  same 1/256-cell lattice) each read the density texel under them, and an exponential race picks
  one (sub-sample j wins with probability about ``d_j / sum d``: ``d_j * E_best > d_best * E_j``
  with ``E`` from a fixed host table of 256 exponential quantiles, so the choice is products and
  compares only, exact on every device). The keep test weighs the cell's density mass against
  how much of the colony's footprint survives follow (see ``colony_centres``), so a thin density
  (joints, pits, board ends) still gets colonies centred on it, and the tile cover is about the
  no-density figure times the density's mean, whatever its shape and follow. Cells with no
  density keep the plain jitter and are never kept.
- The texel is moved by a smooth noise warp per level (amplitude ``lobes * 0.5 * R_L``,
  frequency ``min(nb * 2^L, 256)``) before the distance, so outlines get lobes at every size. Each colony is a cone ``c = max(0, 1 - d / R)``; colonies merge through
  the probabilistic union ``F = 1 - prod(1 - c)``, which fills the neck where two touch.
- The edge is broken by a fractal noise N in [-1, 1] (tilted-lattice perlin octaves from
  ``clamp(round(1 / size), 1, 128)`` cells per tile, gain 0.7, 7 octaves, band-limited like fbm;
  the rim distance uses a twin Hs with only the first 3 octaves, so it does not alias),
  gated so it never makes specks far from a colony:
  ``H = F + edge * 0.9 * N * clamp(F / T, 0, 1) - t``,
  ``t = T + follow * (1 - density(p)) * (1 - T)``. H is 0 on the outline.
- id / random: the colony with the largest cone at the texel (first wins on ties, loop order
  level, dy, dx). id = 1 + its index over all levels; random = a per-colony value in [0, 1).
- interior: worley cells of about ``grain`` (``ng = clamp(round(1 / grain), 2, 1024)`` per
  tile): granular = a domed grain with a random tone per cell; cracked = plates with a random
  tone, separated by thin cracks (areolate lichen, salt crust); smooth = band-limited perlin
  octaves.
- rough (0 = none of this): the octaves of N from the fourth on are up to 1 + 3 rough times as loud
  and go on to the texel, a second warp of 4 cells per lobe crooks the outline, rosette lobes bend,
  and the interior is cut from bent cells (patina/tex/reference/grain.py): grains with creases between
  them, plates whose cracks open and close, a grain of their own; porosity's granules are the same
  bent cells in uneven sizes.

Pass 2, edge (``patch_edge``, shared with seep): central differences of H give the slope g in
texels; ``mask = clamp(0.5 + H / g, 0, 1)`` (an anti-aliased hard edge one texel wide at every
size), the distance inside ``D = max(Hs, 0) / g(Hs)`` texels, ``rim = mask * (1 - clamp(D / rim, 0,
1))^2`` (crisp at the outline, fading inwards over ``rim``), and
``height = mask * smoothstep(0, 1, clamp(D / rim, 0, 1)) * (0.6 + 0.4 interior)``.
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference import grain, rng
from patina.tex.reference.fbm import SQRT5, octave_weight
from patina.tex.reference.fractal import noise, smooth, tilted_at
from patina.tex.reference.value_noise import lattice_offset
from patina.tex.reference.worley import worley_at

F32 = np.float32
U32 = np.uint32
TEXTURES = ("granular", "cracked", "smooth", "tufted")
FORMS = ("patch", "rosette", "cushion")
DIRECTIONS = ("x", "y")
T0 = F32(0.35)
GAIN = F32(0.7)
EDGE_OCTAVES = 7
ROUGH_OCTAVES = 11  # with rough: down to the texel at any size
COARSE = 3          # octaves of the smooth field that measures distances inside the patch
LEVEL_SALT = 0x51
GRANULAR_MEAN = F32(0.39)   # measured means of the interior patterns (band-limit target)
CRACKED_MEAN = F32(0.565)
TUFT_MEAN = F32(0.3)
SQRT2 = F32(1.4142135)


# ---- host maths shared with the node module

def base_cells(size_tex: float, w: int) -> int:
    """Cells per tile edge of level 0 (size in texels, w the tile width in texels)."""
    s = float(np.float32(size_tex)) / float(w)
    return max(1, int(math.floor(1.0 / (2.4 * s))))


def level_cells(n0: int, L: int, div: int, axis: int) -> tuple[int, int]:
    """(cells across, cells down) of level L: n0 * 2^L each way, divided by the whole-number
    stretch ``div`` (at least 1 cell) along the stretched axis (0 = x, 1 = y)."""
    nL = n0 << L
    short = max(1, nL // div)
    return (short, nL) if axis == 0 else (nL, short)


def centre_rows(n0: int, levels: int, div: int = 1, axis: int = 0) -> tuple[int, int]:
    """(width, height) of the packed centre texture: level L is the block of its cells starting
    at the row after the blocks of the levels above."""
    cells = [level_cells(n0, L, div, axis) for L in range(levels)]
    return max(c[0] for c in cells), sum(c[1] for c in cells)


def noise_cells(size_tex: float, w: int) -> int:
    s = float(np.float32(size_tex)) / float(w)
    return int(min(max(round(1.0 / s), 1), 128))


def amount_terms(amount):
    """(keep probability, outline level t0): up to 0.5 amount thins the colonies out; above it
    every candidate is kept and the outline moves outwards, so colonies grow and merge."""
    a = float(np.float32(amount))
    keep = F32(min(1.0, 2.0 * a))
    t0 = F32(float(T0) * (1.0 - 0.9 * max(0.0, 2.0 * a - 1.0)))
    return keep, t0


SUBS = 16           # density sub-samples per cell edge (centre placement)
DISC = 64           # footprint samples of a colony (keep test with density)
CENTRE_SALT = 0xC5


def exp_table():
    """256 quantiles of the unit exponential, the race keys of the centre placement (host maths:
    the shader gets the same float32 values in its table)."""
    k = np.arange(256, dtype=np.float64)
    return (-np.log1p(-(k + 0.5) / 256.0)).astype(F32)


def grain_cells(grain_tex: float, w: int) -> int:
    g = float(np.float32(grain_tex)) / float(w)
    return int(min(max(round(1.0 / g), 2), 1024))


# ---- noise at arbitrary tile coordinates

def edge_noise(s, u, v, nb: int, n_tex: int, octaves: int = EDGE_OCTAVES):
    """Fractal noise in about [-1, 1]: tilted perlin octaves from nb cells per tile, gain GAIN,
    band-limited (octave_weight) and divided by the sum of all amplitudes (fbm's centred sum)."""
    return edge_noise2(s, u, v, nb, n_tex, octaves)[0]


def edge_noise2(s, u, v, nb: int, n_tex: int, octaves: int = EDGE_OCTAVES, rough=0.0):
    """(edge_noise, its first COARSE octaves only), both over the same divisor. rough > 0: the
    octaves from COARSE on 1 + rough, 1 + 2 rough, then 1 + 3 rough times as loud, and up to ROUGH_OCTAVES of them."""
    acc = np.zeros(np.shape(u), F32)
    coarse = acc
    full = F32(0.0)
    a = F32(1.0)
    for k in range(ROUGH_OCTAVES if rough > 0 else octaves):
        if k == COARSE:
            coarse = acc
        fk = nb << k
        wk = octave_weight(k, fk, n_tex, SQRT5)
        if wk > 0:
            sk = s if k == 0 else rng.hash_seed(s, k)
            n = (tilted_at(sk, k, u, v, fk) * SQRT2).astype(F32)
            g = F32(a * F32(F32(1.0) + F32(rough) * F32(min(k, 5) - 2))) if rough > 0 and k >= COARSE else a
            acc = (acc + F32(g * wk) * n).astype(F32)
        if k < octaves:
            full = F32(full + a)
        a = F32(a * GAIN)
    if octaves <= COARSE:
        coarse = acc
    return (acc / full).astype(F32), (coarse / full).astype(F32)


def texel_coords(w: int, h: int):
    x = ((np.arange(w, dtype=F32) + F32(0.5)) / F32(w)).astype(F32)
    y = ((np.arange(h, dtype=F32) + F32(0.5)) / F32(h)).astype(F32)
    return np.meshgrid(x, y, indexing="xy")


def smoothstep01(x):
    x = np.clip(x, F32(0.0), F32(1.0)).astype(F32)
    return (x * x * (F32(3.0) - F32(2.0) * x)).astype(F32)


# ---- pass 2, shared with seep

def _slope(H):
    gx = ((np.roll(H, -1, axis=1) - np.roll(H, 1, axis=1)) * F32(0.5)).astype(F32)
    gy = ((np.roll(H, -1, axis=0) - np.roll(H, 1, axis=0)) * F32(0.5)).astype(F32)
    return np.maximum(np.sqrt(gx * gx + gy * gy).astype(F32), F32(1e-6))


def patch_edge(H, Hs, interior, rim_tex, feather=0.0, radial=None):
    """mask, rim, height from the signed field H (0 on the outline, positive inside) and its
    smooth twin Hs (the same without the fine edge octaves), which measures the distance.
    feather (> 0, colonies(feather=)): the mask thins out through the interior's grains over the outer
    feather share of each colony's radius (t = (1 - radial) / feather)."""
    H = np.asarray(H, F32)
    Hs = np.asarray(Hs, F32)
    mask = np.clip(F32(0.5) + H / _slope(H), F32(0.0), F32(1.0)).astype(F32)
    D = (np.maximum(Hs, F32(0.0)) / _slope(Hs)).astype(F32)
    r = np.clip(D / F32(max(F32(rim_tex), F32(1e-3))), F32(0.0), F32(1.0)).astype(F32)
    q = (F32(1.0) - r).astype(F32)
    rim = (mask * (q * q)).astype(F32)
    tone = F32(1.0) if interior is None else (F32(0.6) + F32(0.4) * np.asarray(interior, F32))
    height = (mask * smoothstep01(r) * tone).astype(F32)
    if feather > 0:
        g = F32(0.5) if interior is None else np.asarray(interior, F32)
        t = np.clip((F32(1.0) - np.asarray(radial, F32)) / F32(feather), F32(0.0), F32(1.0)).astype(F32)
        k = np.clip(t + F32(0.8) * (g - F32(0.5)) * (F32(1.0) - t), F32(0.0), F32(1.0)).astype(F32)
        mask = (mask * (k * k * (F32(3.0) - F32(2.0) * k))).astype(F32)
    return mask, rim, height


# ---- pass 1

def _granules(s, u, v, ng: int, rough=0.0, n_tex=1):
    """(f1, cell value) of the interior's worley cells: the granules porosity opens."""
    si = rng.hash_seed(s, 0x1A7)
    ox, oy = lattice_offset(si)
    U = (u * F32(ng) + ox).astype(F32)
    V = (v * F32(ng) + oy).astype(F32)
    if rough > 0:
        bx, by = grain.bend(si, u, v, ng, F32(F32(2.0) * F32(rough)), F32(n_tex))
        U, V = (U + bx).astype(F32), (V + by).astype(F32)
    f1, _, ident = worley_at(si, U, V, ng, F32(0.9), "euclid")
    return f1, ident


def _band(ng: int, n_tex: int):
    """Interior detail weight: cells under 4 texels fade out (none left at 2 texels)."""
    return F32(np.clip(F32(0.5) * (F32(n_tex) / F32(ng)) - F32(1.0), F32(0.0), F32(1.0)))


def _interior_rough(si, u, v, ng: int, texture: str, k, n_tex: int):
    """The interior of a rough patch: grains with crooked borders (grain.cell) and a crease between them,
    plates split by cracks that open and close, a surface of its own down to the texel."""
    one, W = F32(1.0), F32(n_tex)
    fine = noise(rng.hash_seed(si, 0x91), u, v, 3 * ng, W, 8, 0.75)
    broad = noise(rng.hash_seed(si, 0x92), u, v, max(ng // 4, 1), W, 9, 0.6)
    if texture == "smooth":
        return np.clip(F32(0.5) + broad + F32(F32(0.3) * k) * fine, F32(0.0), one).astype(F32)
    ox, oy = lattice_offset(si)
    bx, by = grain.bend(si, u, v, ng, k, W)
    f1, ident, border = grain.cell(si, ((u * F32(ng) + ox) + bx).astype(F32), ((v * F32(ng) + oy) + by).astype(F32), ng)
    m = min(k, one)
    if texture == "granular":
        dome = np.clip(one - f1 * F32(1.3), F32(0.0), one).astype(F32)
        pat = ((F32(0.35) * dome + F32(0.65) * ident * (F32(0.5) + F32(0.5) * dome))
               * (one - F32(F32(0.6) * m) * (one - smooth(0.0, 0.25, border)))).astype(F32)
        mean = F32(F32(0.39) - F32(0.08) * m)              # measured, like the means above
    elif texture == "cracked":
        gap = np.maximum(F32(0.035) + F32(F32(0.25) * k) * broad, F32(0.0)).astype(F32)
        t = np.clip((border + F32(F32(0.12) * k) * fine - gap) / F32(0.10), F32(0.0), one).astype(F32)
        pat = (t * t * (F32(3.0) - F32(2.0) * t) * (F32(0.55) + F32(0.45) * ident)).astype(F32)
        mean = F32(F32(0.565) - F32(0.03) * m)
    else:
        pat = (np.clip(one - f1 * F32(1.6), F32(0.0), one) * (F32(0.55) + F32(0.45) * ident)).astype(F32)
        mean = F32(0.27)
    loud = F32(1.8) if texture == "tufted" else F32(0.9)
    pat = np.clip(pat * (one + F32(loud * k) * fine), F32(0.0), one).astype(F32)
    out = (mean + (pat - mean) * _band(ng, n_tex)).astype(F32)
    if texture == "tufted":
        out = np.clip(out * (one + F32(1.8) * broad) + F32(0.5) * broad + F32(0.1), F32(0.0), one).astype(F32)
    return out


def _interior(s, u, v, ng: int, texture: str, n_tex: int, rough=0.0):
    si = rng.hash_seed(s, 0x1A7)
    if rough > 0:
        return _interior_rough(si, u, v, ng, texture, F32(F32(2.0) * F32(rough)), n_tex)
    if texture == "smooth":
        return (F32(0.5) + F32(0.5) * edge_noise(si, u, v, max(ng // 4, 1), n_tex, 3)).astype(F32)
    ox, oy = lattice_offset(si)
    U = (u * F32(ng) + ox).astype(F32)
    V = (v * F32(ng) + oy).astype(F32)
    f1, f2, ident = worley_at(si, U, V, ng, F32(0.9), "euclid")
    if texture == "granular":
        dome = np.clip(F32(1.0) - f1 * F32(1.3), F32(0.0), F32(1.0)).astype(F32)
        pat = np.clip(F32(0.35) * dome + F32(0.65) * ident * (F32(0.5) + F32(0.5) * dome),
                      F32(0.0), F32(1.0)).astype(F32)
        mean = GRANULAR_MEAN
    elif texture == "cracked":
        plate = smoothstep01(((f2 - f1) - F32(0.04)) / F32(0.16))
        pat = (plate * (F32(0.55) + F32(0.45) * ident)).astype(F32)
        mean = CRACKED_MEAN
    else:
        # tufted: small domed tips of random tone with dark gaps, on soft lumps four cells wide
        tip = np.clip(F32(1.0) - f1 * F32(1.6), F32(0.0), F32(1.0)).astype(F32)
        pat = (tip * (F32(0.55) + F32(0.45) * ident)).astype(F32)
        mean = TUFT_MEAN
    # band limit: cells under 4 texels fade to the pattern's mean (none left at 2 texels)
    wgt = _band(ng, n_tex)
    out = (mean + (pat - mean) * wgt).astype(F32)
    if texture == "tufted":
        lump = edge_noise(rng.hash_seed(si, 0x70), u, v, max(ng // 4, 1), n_tex, 3)
        out = np.clip(out * (F32(1.0) + F32(0.9) * lump) + F32(0.25) * lump + F32(0.1),
                      F32(0.0), F32(1.0)).astype(F32)
    return out


def disc_offsets():
    """DISC points of a sunflower spiral in the unit disc: x, y in 1/1024 (integers) and the
    float32 margin ``1 - r`` of each (how far inside the covered radius it sits), the footprint
    samples of the keep test."""
    k = np.arange(DISC, dtype=np.float64)
    r = np.sqrt((k + 0.5) / DISC)
    a = k * math.pi * (3.0 - math.sqrt(5.0))
    return (np.rint(1024 * r * np.cos(a)).astype(np.int64),
            np.rint(1024 * r * np.sin(a)).astype(np.int64), (1.0 - r).astype(F32))


def centre_table():
    """The centre pass's table: 256 race keys, then DISC (x, y, 1 - r) footprint points."""
    ox, oy, mg = disc_offsets()
    return np.concatenate([exp_table(), np.stack([ox, oy, mg], 1).reshape(-1).astype(F32)])


def _dens_at(density, gx, gy, nx, ny):
    """Density texel under global 1/256-cell coordinates (gx, gy) of a level with nx x ny cells
    (integers, wrapped), clamped to 0..1."""
    h, w = density.shape
    sx, sy = nx * 256, ny * 256
    tx = ((gx % sx) * w) // sx
    ty = ((gy % sy) * h) // sy
    return np.clip(density[ty, tx], F32(0.0), F32(1.0)).astype(F32)


def colony_centres(s, density, n0: int, levels: int, size, keep_p, t0, follow, div=1, axis=0,
                   reach=F32(1.0)):
    """Per level, (qx, qy, kept) arrays of shape (ny, nx) indexed [cy, cx]: the chosen jitter in
    1/256 cell and whether the colony is kept (pattern/colonies_centres.wgsl).

    Centre: an exponential race over SUBS x SUBS jittered sub-samples, weight = density there.
    Keep: ``keep_r * n < keep_p * m_c * (DISC + 1)``, with ``m_c`` the cell's mean density (the
    sub-samples) and ``n`` how many of the footprint points (the centre plus DISC sunflower points
    within the covered radius ``(1 - t0) * radius``) survive follow: a point at relative radius r
    with density d stays inside the outline when ``follow * (1 - d) < 1 - r`` (the cone is above
    the raised threshold ``t`` there). So the expected covered area per cell is ``keep_p`` times
    the cell's density mass, whatever the density's shape (joints, pits, soft gradients) and
    follow: the tile cover is about the no-density figure times the density's mean. Stretched
    colonies (``div`` > 1) have cells ``div`` times longer along their axis; in cell units the
    footprint is the same disc."""
    table = exp_table()
    ox, oy, mg = disc_offsets()
    f = F32(follow)
    spread = F32(F32(1.0) - F32(t0))
    out = []
    for L in range(levels):
        nL = n0 << L
        nx, ny = level_cells(n0, L, div, axis)
        sL = rng.hash_seed(s, LEVEL_SALT + L)
        sc = rng.hash_seed(sL, CENTRE_SALT)
        RL = F32(size * F32(1.0 / (1 << L)))
        cy, cx = np.mgrid[0:ny, 0:nx]
        cx, cy = cx.astype(U32), cy.astype(U32)
        hh = rng.hash3(sL, cx, cy, U32(0))
        bx = (hh >> U32(24)).astype(np.int64)
        by = (rng.lowbias32(hh) >> U32(24)).astype(np.int64)
        bd = np.zeros((ny, nx), F32)
        be = np.ones((ny, nx), F32)
        tot = np.zeros((ny, nx), F32)
        gx0 = cx.astype(np.int64) * 256
        gy0 = cy.astype(np.int64) * 256
        for j in range(SUBS * SUBS):
            hj = rng.hash3(sc, cx, cy, U32(j))
            px = (j % SUBS) * 16 + (hj & U32(15)).astype(np.int64)
            py = (j // SUBS) * 16 + ((hj >> U32(4)) & U32(15)).astype(np.int64)
            e = table[((hj >> U32(8)) & U32(255)).astype(np.int64)]
            d = _dens_at(density, gx0 + px, gy0 + py, nx, ny)
            tot = (tot + d).astype(F32)
            win = (d * be).astype(F32) > (bd * e).astype(F32)
            bd = np.where(win, d, bd).astype(F32)
            be = np.where(win, e, be).astype(F32)
            bx = np.where(win, px, bx)
            by = np.where(win, py, by)
        # footprint: the centre and DISC points within the colony's covered radius
        rad = ((RL * (F32(0.5) + F32(0.5) * rng.u01(rng.hash3(sL, cx, cy, U32(2))))).astype(F32)
               * reach).astype(F32)
        ri = np.floor(((spread * rad).astype(F32) * F32(nL * 256)).astype(F32)).astype(np.int64)
        n = ((f * (F32(1.0) - bd)).astype(F32) < F32(1.0)).astype(np.int64)
        for k in range(DISC):
            fx = gx0 + bx + (ri * (ox[k] + 1024)) // 1024 - ri
            fy = gy0 + by + (ri * (oy[k] + 1024)) // 1024 - ri
            d = _dens_at(density, fx, fy, nx, ny)
            n = n + ((f * (F32(1.0) - d)).astype(F32) < mg[k]).astype(np.int64)
        m_c = (tot * F32(1.0 / (SUBS * SUBS))).astype(F32)
        keep_r = rng.u01(rng.hash3(sL, cx, cy, U32(1)))
        kept = ((keep_r * n.astype(F32)).astype(F32)
                < ((F32(keep_p) * m_c).astype(F32) * F32(DISC + 1)).astype(F32))
        out.append((bx.astype(U32), by.astype(U32), kept))
    return out


TAU = F32(6.2831855)


def colonies_field(ctx, density, params):
    """Pass 1. Returns a dict: field / field_s (H and Hs, or with ``split`` A and As), id,
    random, interior, radial (per colony, unsplit only), best (the strongest cone), B (the share
    of the outline threshold that t0 scales: 1 - follow (1 - density), or 1)."""
    w, h = ctx.size
    s = rng.hash_seed(ctx.seed, params["seed"])
    size_tex = F32(params["size"])
    n0 = base_cells(size_tex, w)
    nb = noise_cells(size_tex, w)
    ng = grain_cells(params["grain"], w)
    levels = int(params["levels"])
    keep_p, t0 = amount_terms(params["amount"])
    size = F32(size_tex / F32(w))
    form = params.get("form", "patch")
    div = int(params.get("stretch", 1))
    axis = DIRECTIONS.index(params.get("direction", "x"))
    u, v = texel_coords(w, h)
    prod = np.ones((h, w), F32)
    best = np.zeros((h, w), F32)
    ident = np.zeros((h, w), U32)
    rand = np.zeros((h, w), F32)
    base_id = 0
    rough = float(params.get("rough", 0.0))
    lob = F32(F32(params["lobes"]) * F32(0.5))
    if form == "rosette":
        lob = F32(lob * F32(0.3))                 # rosettes: round, the lobes are radial
    amp = F32(F32(params["lobes"]) * F32(0.45))
    sw = rng.hash_seed(s, 0x3A)
    reach = reach_of(params.get("cover", 0.0), params.get("porosity", 0.0))
    centres = None
    if density is not None:
        centres = colony_centres(s, density, n0, levels, size, keep_p, t0, params["follow"],
                                 div, axis, reach)
    for L in range(levels):
        nL = n0 << L
        nx, ny = level_cells(n0, L, div, axis)
        sL = rng.hash_seed(s, LEVEL_SALT + L)
        RL = F32(size * F32(1.0 / (1 << L)))
        # lobes: warp the texel by a smooth noise at this level's own scale before the distance
        fw = min(nb << L, 256)
        swL = rng.hash_seed(sw, L)
        aw = F32(lob * RL)
        wu = (u + aw * (tilted_at(swL, 0, u, v, fw) * SQRT2)).astype(F32)
        wv = (v + aw * (tilted_at(rng.hash_seed(swL, 1), 1, u, v, fw) * SQRT2)).astype(F32)
        twist = F32(0.0)
        if rough > 0:
            # smaller lobes on the big ones, bent rosette lobes
            k, W = F32(F32(2.0) * F32(rough)), F32(w)
            ab = F32(F32(F32(0.35) * k) * RL)
            wu = (wu + ab * noise(rng.hash_seed(swL, 2), u, v, 4 * fw, W, 3, 0.6)).astype(F32)
            wv = (wv + ab * noise(rng.hash_seed(swL, 3), u, v, 4 * fw, W, 3, 0.6)).astype(F32)
            twist = (F32(F32(0.9) * k) * noise(rng.hash_seed(swL, 4), u, v, 2 * fw, W, 2, 0.5)).astype(F32)
        cu = (wu * F32(nx)).astype(F32)
        cv = (wv * F32(ny)).astype(F32)
        iu, iv = np.floor(cu), np.floor(cv)
        fu, fv = (cu - iu).astype(F32), (cv - iv).astype(F32)
        iu, iv = iu.astype(np.int64), iv.astype(np.int64)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                cx = ((iu + dx) % nx).astype(U32)
                cy = ((iv + dy) % ny).astype(U32)
                if centres is None:
                    hh = rng.hash3(sL, cx, cy, U32(0))
                    qx = (hh >> U32(24)).astype(U32)               # jitter quantised to 1/256 cell
                    qy = (rng.lowbias32(hh) >> U32(24)).astype(U32)
                else:
                    # the centre placed by density and the keep decision (colony_centres)
                    gx, gy, gk = centres[L]
                    qx, qy = gx[cy, cx], gy[cy, cx]
                jx = ((qx.astype(F32) + F32(0.5)) / F32(256.0)).astype(F32)
                jy = ((qy.astype(F32) + F32(0.5)) / F32(256.0)).astype(F32)
                keep_r = rng.u01(rng.hash3(sL, cx, cy, U32(1)))
                rad = ((RL * (F32(0.5) + F32(0.5) * rng.u01(rng.hash3(sL, cx, cy, U32(2))))).astype(F32)
                       * reach).astype(F32)
                keep = keep_r < keep_p if centres is None else gk[cy, cx]
                # distances in cells of the unstretched level: a stretched cell is longer
                ddx = (((F32(dx) + jx) - fu) / F32(nL)).astype(F32)
                ddy = (((F32(dy) + jy) - fv) / F32(nL)).astype(F32)
                d = np.sqrt(ddx * ddx + ddy * ddy).astype(F32)
                if form == "rosette":
                    # radial lobes: 7..14 per colony, rounded tips and notches between them,
                    # their lengths uneven (a second set of 3 more lobes)
                    hk = rng.hash3(sL, cx, cy, U32(4))
                    kk = F32(7) + (hk >> U32(29)).astype(F32)
                    ph = (rng.u01(rng.hash3(sL, cx, cy, U32(5))) * TAU).astype(F32)
                    ph2 = (rng.u01(hk) * TAU).astype(F32)
                    ang = (np.arctan2(ddy, ddx) + twist).astype(F32)
                    l1 = np.abs(np.cos((F32(0.5) * (kk * ang + ph)).astype(F32))).astype(F32)
                    l2 = np.abs(np.cos((F32(0.5) * ((kk + F32(3)) * ang + ph2)).astype(F32))).astype(F32)
                    lobe = (F32(0.65) * l1 + F32(0.35) * l2).astype(F32)
                    d = (d / ((F32(1.0) - amp) + amp * lobe)).astype(F32)
                c = np.where(keep, np.maximum(F32(1.0) - d / rad, F32(0.0)), F32(0.0)).astype(F32)
                prod = (prod * (F32(1.0) - c)).astype(F32)
                win = c > best
                best = np.where(win, c, best).astype(F32)
                cid = (U32(1 + base_id) + cy * U32(nx) + cx).astype(U32)
                ident = np.where(win, cid, ident)
                rand = np.where(win, rng.u01(rng.hash3(sL, cx, cy, U32(3))), rand).astype(F32)
        base_id += nx * ny
    F = (F32(1.0) - prod).astype(F32)
    fray = F32(rough)
    if form == "rosette":
        fray = F32(F32(0.4) * fray)               # a rosette keeps its lobes
    N, Ns = edge_noise2(rng.hash_seed(s, 0xED), u, v, nb, min(w, h), rough=fray)
    gate = np.clip(F / T0, F32(0.0), F32(1.0)).astype(F32)
    e = F32(F32(params["edge"]) * F32(0.9))
    interior = _interior(s, u, v, ng, params["texture"], min(w, h), rough)
    out = {"id": ident, "random": rand, "interior": interior, "best": best, "F": F}
    if split_mode(params):
        # A - t0 B is H: t = t0 + follow (1 - d)(1 - t0) = 1 - (1 - t0) B
        Fe = (F + e * N * gate).astype(F32)
        Fs = (F + e * Ns * gate).astype(F32)
        B = np.ones((h, w), F32)
        if density is not None:
            fd = (F32(params["follow"]) * (F32(1.0) - np.clip(density, F32(0.0), F32(1.0)))).astype(F32)
            Fe = (Fe - fd).astype(F32)
            Fs = (Fs - fd).astype(F32)
            B = (F32(1.0) - fd).astype(F32)
        out.update(field=Fe, field_s=Fs, B=B)
        return out
    t = t0
    if density is not None:
        dp = np.clip(density, F32(0.0), F32(1.0)).astype(F32)
        t = (t0 + F32(params["follow"]) * (F32(1.0) - dp) * (F32(1.0) - t0)).astype(F32)
    H = ((F + e * N * gate) - t).astype(F32)
    Hs = ((F + e * Ns * gate) - t).astype(F32)
    out.update(field=H, field_s=Hs, radial=_radial(F, (F32(1.0) - t)))
    return out


def _radial(cone, span):
    """0 at the centre, 1 on the outline (before the edge noise): the outline sits where the
    merged cones F reach t, so ``(1 - F) / (1 - t)`` (merged colonies share one field, deep inside
    a carpet is 0). With the strongest single cone instead of F: each colony's own (cushion domes)."""
    span = np.maximum(np.asarray(span, F32), F32(1e-6)).astype(F32)
    return np.clip((F32(1.0) - cone) / span, F32(0.0), F32(1.0)).astype(F32)


def outline_cover(cover, porosity) -> float:
    """The share the outlines need so that the grains inside them cover ``cover``: porosity keeps
    about 1 - 0.65 porosity of the outlined area (at most 0.98)."""
    return min(0.98, float(F32(cover)) / (1.0 - 0.65 * float(F32(porosity))))


def reach_of(cover, porosity=0.0) -> F32:
    """Radius factor in cover mode: above 40 % outline cover the colonies reach further, so they
    can merge into a carpet with holes (1 at 0.4 and below, 1.9 at 1)."""
    if float(F32(cover)) <= 0.0:
        return F32(1.0)
    return F32(1.0 + 1.5 * max(0.0, outline_cover(cover, porosity) - 0.4))


def split_mode(params) -> bool:
    """cover, porosity and cushions need the outline level after the field pass (the apply pass)."""
    return (float(params.get("cover", 0.0)) > 0.0 or float(params.get("porosity", 0.0)) > 0.0
            or params.get("form", "patch") == "cushion")


# ---- cover: the outline level from a histogram of A / B

COVER_BINS = 254
COVER_LO = F32(-0.5)
COVER_SCALE = F32(127.0)        # bins per unit: 254 bins over [-0.5, 1.5]
DENS_UNITS = 64                 # density quantised to 1/64 in the histogram's bin 254
T_MIN = F32(0.02)
T_MAX = F32(1.5)


def cover_histogram(A, B, density, gate=None):
    """256 integer bins: 0..253 count G = A / B (the outline level at which a texel would just be
    inside) over [-0.5, 1.5], bin 254 the density sum in 1/64 (each texel 64 without density).
    With gate (porosity's grain field), texels in a gap (gate <= 0) count as never inside."""
    G = np.where(B > F32(1e-4), (A / np.maximum(B, F32(1e-4))).astype(F32), COVER_LO)
    if gate is not None:
        G = np.where(gate > F32(0.0), G, COVER_LO)
    G = np.clip(G, COVER_LO, T_MAX).astype(F32)
    b = np.minimum(np.floor(((G - COVER_LO) * COVER_SCALE).astype(F32)).astype(np.int64),
                   COVER_BINS - 1)
    hist = np.bincount(b.ravel(), minlength=256).astype(np.int64)
    if density is None:
        hist[COVER_BINS] = DENS_UNITS * A.size
    else:
        dq = np.floor((np.clip(density, F32(0.0), F32(1.0)) * F32(DENS_UNITS) + F32(0.5)).astype(F32))
        hist[COVER_BINS] = int(dq.astype(np.int64).sum())
    return hist


def cover_level(hist, cover):
    """t0 so that about ``cover`` x the density's mean (the tile without density) is inside the
    outlines: the level that ``cover * density sum`` texels of G lie above (pattern/colonies_cover_level.wgsl)."""
    total = F32(0.0)
    for b in range(COVER_BINS):
        total = F32(total + F32(hist[b]))
    dsum = F32(F32(hist[COVER_BINS]) * F32(1.0 / DENS_UNITS))
    goal = F32(total - F32(F32(cover) * dsum))
    cum = F32(0.0)
    t = T_MAX
    for b in range(COVER_BINS):
        c = F32(hist[b])
        if c > 0 and F32(cum + c) >= goal:
            frac = min(max(F32((goal - cum) / c), F32(0.0)), F32(1.0))
            t = F32(COVER_LO + F32(F32(b) + frac) / COVER_SCALE)
            break
        cum = F32(cum + c)
    return F32(min(max(t, T_MIN), T_MAX))


def granule_field(fd, params, radial, n_tex):
    """porosity's grain field S (positive inside a kept grain), see colonies_apply."""
    por = F32(params["porosity"])
    ng = grain_cells(params["grain"], n_tex["w"])
    wgt = _band(ng, n_tex["n"])
    f1, cell = fd["granules"]
    g = (por * (F32(0.25) + F32(0.75) * radial)).astype(F32)
    rg = (F32(0.75) - F32(0.45) * g).astype(F32)
    rough = F32(params.get("rough", 0.0))
    if rough > 0:                                    # big and small ones
        q = (cell * F32(61.0)).astype(F32)
        rg = (rg * (F32(1.0) + min(rough, F32(0.5)) * ((q - np.floor(q)) - F32(0.5)) * F32(1.2))).astype(F32)
    S = np.where(cell >= g, rg - f1, F32(-0.5)).astype(F32)
    # grains under 4 texels fade to their mean: inside where over half the area is kept
    E = ((F32(1.0) - g) * np.minimum(F32(1.0), F32(3.1415927) * rg * rg)).astype(F32)
    return (wgt * S + (F32(1.0) - wgt) * (E - F32(0.5))).astype(F32)


def apply_terms(fd, t0):
    """H, Hs and radial for the outline level t0 (split mode)."""
    A, As, B = fd["field"], fd["field_s"], fd["B"]
    t0 = F32(t0)
    H = (A - t0 * B).astype(F32)
    Hs = (As - t0 * B).astype(F32)
    radial = _radial(fd["F"], ((F32(1.0) - t0) * B).astype(F32))
    return H, Hs, radial


def colonies_apply(fd, params, t0, n_tex, S=None):
    """Split mode, after the level is known: H, Hs, radial and the height tone (pattern/colonies_apply.wgsl).
    porosity: the interior's worley cells become granules that open towards the outline: a
    granule stays with probability 1 - g (g = porosity (0.25 + 0.75 radial)), its radius in cells
    rg = 0.75 - 0.45 g; H becomes min(H, granule field), so gaps show the ground and the edge
    breaks into specks. Grains under 4 texels fade (like the interior) to their mean field
    E - 0.5, E = (1 - g) min(1, pi rg^2) the kept share: the outline then pulls in to where
    over half is kept, so the cover stays about the same at every size. With cover the grain
    field S comes from the first level estimate (passed in). cushion: the height tone is a dome
    per colony, sqrt(1 - r^2) with r the colony's own radial position, times the interior lumps."""
    H, Hs, radial = apply_terms(fd, t0)
    if float(params.get("porosity", 0.0)) > 0:
        if S is None:
            S = granule_field(fd, params, radial, n_tex)
        H = np.minimum(H, S).astype(F32)
    tone = fd["interior"]
    if params.get("form", "patch") == "cushion":
        own = _radial(fd["best"], ((F32(1.0) - F32(t0)) * fd["B"]).astype(F32))   # each colony's own
        dome = np.sqrt(np.maximum(F32(1.0) - own * own, F32(0.0))).astype(F32)
        shape = (dome * (F32(0.35) + F32(0.65) * fd["interior"])).astype(F32)
        tone = ((shape - F32(0.6)) / F32(0.4)).astype(F32)     # patch_edge's tone 0.6 + 0.4 x
    return H, Hs, radial, tone


def colonies(ctx, inputs, params):
    density = inputs.get("density")
    if density is not None:
        density = np.asarray(density, F32)
    fd = colonies_field(ctx, density, params)
    if not split_mode(params):
        mask, rim, height = patch_edge(fd["field"], fd["field_s"], fd["interior"], params["rim_width"],
                                       params.get("feather", 0.0), fd["radial"])
        radial = fd["radial"]
    else:
        w, h = ctx.size
        if float(params.get("porosity", 0.0)) > 0:
            s = rng.hash_seed(ctx.seed, params["seed"])
            u, v = texel_coords(w, h)
            fd["granules"] = _granules(s, u, v, grain_cells(params["grain"], w), float(params.get("rough", 0.0)), min(w, h))
        _, t0 = amount_terms(params["amount"])
        nt = {"w": w, "n": min(w, h)}
        S = None
        if float(params.get("cover", 0.0)) > 0:
            por = float(params.get("porosity", 0.0))
            t0 = cover_level(cover_histogram(fd["field"], fd["B"], density),
                             outline_cover(params["cover"], por) if por > 0 else params["cover"])
            if por > 0:
                # the grains of that outline, then the level again counting only kept grains
                S = granule_field(fd, params, apply_terms(fd, t0)[2], nt)
                t0 = cover_level(cover_histogram(fd["field"], fd["B"], density, S), params["cover"])
        H, Hs, radial, tone = colonies_apply(fd, params, t0, nt, S)
        mask, rim, height = patch_edge(H, Hs, tone, params["rim_width"], params.get("feather", 0.0), radial)
    return {"mask": mask, "interior": fd["interior"], "rim": rim, "height": height, "id": fd["id"],
            "random": fd["random"], "radial": radial}
