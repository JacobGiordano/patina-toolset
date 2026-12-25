"""numpy reference for the fractures node (patina/tex/wgsl/pattern/fractures.wgsl).

How it works (all distances in tile widths unless noted):

- network: main fractures are the edges of a jittered Voronoi diagram with `scale` cells per
  tile, its domain warped by a smooth noise (`wiggle`) so the edges wander. The distance to the
  nearest edge is the smallest perpendicular-bisector distance (|p - pk|^2 - |p - pi|^2) /
  (2 |pk - pi|) over the 5 x 5 cells around the texel, i the nearest point.
- lines: `count` long fractures, each the zero set of g = K . uv + phase + A n(uv), K an integer
  vector (so the line wraps) chosen nearest to `angle` +- `angle_spread` / 2, n a smooth noise;
  the distance is |g - round(g)| / |grad g| (central differences).
- branches: a second, finer Voronoi (`detail` cells per tile) whose edges are kept with
  probability BRANCH_KEEP per edge (hash of the two cells), inside patches from a smooth noise
  (their share grows with `branches`); the width tapers to nothing at a patch's border, so the
  secondary cracks thin out instead of stopping; in lines mode they also fade out over `reach`
  from the main fractures.
- ids: `id` is the main plate (network: 1 + the nearest main cell's key; lines: 1), `uv` the
  offset from that cell's point in plate widths (lines: 0), `crack_id` the crack nearest to the
  texel: a main network edge (1 + lo * S^2 + hi of the two cells' keys), a long fracture piece
  (1 + 16 k + piece; `line_pieces` per unit of a = -ky u + kx v, about a quarter of the tile
  each) or a secondary edge (SEC_BASE + 1 + lo * D^2 + hi), the same choice as `dist`.
- lines directions: the line angle of K (`line_angle`) and its passes per tile |kx| + |ky|
  (`strands_of`): 0 and 90 degrees 1 pass, +-45 2, +-26.6 and +-63.4 3; `strands` caps it.
- profile: a V groove over the half width; half widths under 1 texel are widened to 1
  and dimmed by the same factor, so thin cracks keep their average at every resolution.
- rough (k = 2 x rough, reference/crack.py): the space the cracks are drawn in is bent by a noise that goes on from
  `wiggle` down to the texel, the cracks open and close along their way, every network edge and every long fracture
  gets its own width, and each side of a crack (the cell it belongs to; the sign of g in lines mode) its own wall with
  broken-out lips and grit. 0 = the plain V groove along smooth lines.
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference import crack as CK
from patina.tex.reference import rng
from patina.tex.reference.fbm import octave_weight

F32 = np.float32
U32 = np.uint32
MODES = ("network", "lines")
JIT = F32(0.85)
BRANCH_DEPTH = F32(0.7)
BRANCH_KEEP = 0.75          # share of secondary edges kept inside a branching region
DIST_MAX = F32(0.5)
# candidate wave vectors for lines (normal of the fracture), first wins on ties
CANDIDATES = ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1))
FD_H = F32(1.0 / 2048.0)
SEC_BASE = 1 << 21          # crack_id of secondary cracks start above every main crack id


def _fade(t):
    return t * t * t * (t * (t * F32(6.0) - F32(15.0)) + F32(10.0))


def _offset(s):
    so = rng.hash_seed(s, 0x0FF5E7)
    return F32(rng.u01(rng.hash2(so, 0, 0))), F32(rng.u01(rng.hash2(so, 1, 0)))


def _grad(s, ix, iy):
    a = (rng.u01(rng.hash2(s, ix, iy)) * F32(6.2831853)).astype(F32)
    return np.cos(a).astype(F32), np.sin(a).astype(F32)


def perlin_at(s, cx, cy, f):
    """noise_perlin_at (lib/noise.wgsl): raw perlin at lattice coords (>= 0), period f."""
    icx, icy = np.floor(cx), np.floor(cy)
    fx, fy = (cx - icx).astype(F32), (cy - icy).astype(F32)
    x0 = icx.astype(np.int64).astype(U32) % U32(f)
    y0 = icy.astype(np.int64).astype(U32) % U32(f)
    x1 = (x0 + U32(1)) % U32(f)
    y1 = (y0 + U32(1)) % U32(f)
    one = F32(1.0)

    def corner(ix, iy, dx, dy):
        gx, gy = _grad(s, ix, iy)
        return (gx * dx + gy * dy).astype(F32)

    n00 = corner(x0, y0, fx, fy)
    n10 = corner(x1, y0, fx - one, fy)
    n01 = corner(x0, y1, fx, fy - one)
    n11 = corner(x1, y1, fx - one, fy - one)
    sx, sy = _fade(fx), _fade(fy)
    a = (n00 * (one - sx) + n10 * sx).astype(F32)
    b = (n01 * (one - sx) + n11 * sx).astype(F32)
    return (a * (one - sy) + b * sy).astype(F32)


def noise(s, ux, uy, f0, octaves, n, gain=F32(0.5)):
    """crk_noise: band-limited perlin sum in about [-1, 1]; uv in [0, 1)."""
    acc = np.zeros_like(ux, dtype=F32)
    tot = F32(0.0)
    a = F32(1.0)
    for k in range(octaves):
        fk = f0 << k
        wk = octave_weight(k, fk, n, F32(1.0))
        sk = rng.hash_seed(s, k)
        ox, oy = _offset(sk)
        cx = (ux * F32(fk) + ox).astype(F32)
        cy = (uy * F32(fk) + oy).astype(F32)
        acc = (acc + (a * wk) * perlin_at(sk, cx, cy, fk)).astype(F32)
        tot = F32(tot + a * wk)
        a = F32(a * F32(gain))
    return (acc / tot * F32(1.41421356)).astype(F32)


def _wrap01(u):
    return (u - np.floor(u)).astype(F32)


def voronoi(s, cx, cy, S, keep, full=False, walls=None):
    """(distance to the nearest edge, to the nearest kept edge), in cells. With full, also the
    nearest cell's key (wy * S + wx), the keys of the cells across the nearest edge and the
    nearest kept edge (the nearest cell's own key where no kept edge is in reach), and the offset
    from the nearest cell's point (cx - px, cy - py), in cells, and the depth of the kept edges around the cell:
    walls = (UX, UY, n, half width in texels, pieces, k)."""
    icx, icy = np.floor(cx).astype(np.int64), np.floor(cy).astype(np.int64)
    px, py, d2, key = [], [], [], []
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            ix, iy = icx + dx, icy + dy
            wx, wy = (ix % S).astype(U32), (iy % S).astype(U32)
            jx = rng.u01(rng.hash3(s, wx, wy, U32(0))).astype(F32)
            jy = rng.u01(rng.hash3(s, wx, wy, U32(1))).astype(F32)
            ptx = (ix.astype(F32) + F32(0.5) + JIT * (jx - F32(0.5))).astype(F32)
            pty = (iy.astype(F32) + F32(0.5) + JIT * (jy - F32(0.5))).astype(F32)
            ex, ey = (cx - ptx).astype(F32), (cy - pty).astype(F32)
            px.append(ptx)
            py.append(pty)
            d2.append((ex * ex + ey * ey).astype(F32))
            key.append((wy * U32(S) + wx).astype(U32))
    px, py, d2, key = np.stack(px), np.stack(py), np.stack(d2), np.stack(key)
    bi = np.argmin(d2, axis=0)
    take = lambda a: np.take_along_axis(a, bi[None], 0)[0]  # noqa: E731
    pix, piy, best, ki = take(px), take(py), take(d2), take(key)
    dall = np.full(cx.shape, F32(1e3), F32)
    dkept = np.full(cx.shape, F32(1e3), F32)
    ja, jk = ki.copy(), ki.copy()
    groove, wl = np.zeros(cx.shape, F32), (F32(1.0), F32(0.0))
    if full:
        UX, UY, n, hw, pcs, kr = walls
        if kr > 0:
            wl = CK.wall(rng.hash_seed(s, U32(31) + ki), UX, UY, pcs, kr, n)
    for k in range(25):
        other = bi != k
        qx, qy = (px[k] - pix).astype(F32), (py[k] - piy).astype(F32)
        ln = np.sqrt(qx * qx + qy * qy).astype(F32)
        bd = ((d2[k] - best) / (F32(2.0) * np.maximum(ln, F32(1e-6)))).astype(F32)
        lo, hi = np.minimum(ki, key[k]), np.maximum(ki, key[k])
        kept = rng.u01(rng.hash3(s, lo, hi, U32(21))) < F32(keep)
        if full:
            wide = (F32(1.0) + min(kr, F32(1.0)) * (F32(1.2) * rng.u01(rng.hash3(s, lo, hi, U32(22))) - F32(0.6))).astype(F32)
            prof = CK.broken((bd / F32(S) * F32(n)).astype(F32), (hw * wide).astype(F32), wl)
            groove = np.where(other & kept, np.maximum(groove, prof), groove).astype(F32)
        wa = other & (bd < dall)
        wk = other & kept & (bd < dkept)
        dall = np.where(wa, bd, dall).astype(F32)
        ja = np.where(wa, key[k], ja)
        dkept = np.where(wk, bd, dkept).astype(F32)
        jk = np.where(wk, key[k], jk)
    if full:
        return dall, dkept, ki, ja, jk, (cx - pix).astype(F32), (cy - piy).astype(F32), groove
    return dall, dkept


def strands_of(k) -> int:
    """How many parallel passes a fracture with wave vector K shows in one tile (|kx| + |ky|)."""
    return abs(int(k[0])) + abs(int(k[1]))


def line_angle(k) -> float:
    """The direction of a fracture with wave vector K in degrees, -90 < a <= 90 (0 = along x,
    90 = along y; +y is down)."""
    a = math.degrees(math.atan2(float(k[0]), -float(k[1])))
    while a <= -90.0:
        a += 180.0
    while a > 90.0:
        a -= 180.0
    return a


def line_vector(angle_deg, spread_deg, s, strands=3):
    """Integer wave vector K of one long fracture: the candidate nearest to its normal among
    those with at most ``strands`` passes per tile."""
    u = F32(rng.u01(rng.hash2(s, 0, 0)))
    th = F32((F32(angle_deg) + (u - F32(0.5)) * F32(spread_deg)) * F32(0.017453292))
    nx, ny = F32(-np.sin(th)), F32(np.cos(th))
    best, bk = F32(-1.0), CANDIDATES[0]
    for kx, ky in CANDIDATES:
        if abs(kx) + abs(ky) > strands:
            continue
        ln = F32(math.sqrt(kx * kx + ky * ky))
        c = F32(abs((F32(kx) * nx + F32(ky) * ny) / ln))
        if c > best:
            best, bk = c, (kx, ky)
    return bk


def line_table(ctx, p):
    """Host table for the shader: one row (kx, ky, phase, pieces) per long fracture (lines mode),
    a zero row otherwise (a table is never empty)."""
    s = rng.hash_seed(ctx.seed, p["seed"])
    rows = []
    if p["mode"] == "lines":
        for k in range(int(p["count"])):
            sk = rng.hash_seed(s, 100 + k)
            kx, ky = line_vector(p["angle"], p["angle_spread"], sk, int(p.get("strands", 3)))
            rows.append((kx, ky, float(rng.u01(rng.hash2(sk, 1, 0))), float(line_pieces(kx, ky))))
    return np.asarray(rows or [(0.0, 0.0, 0.0, 0.0)], dtype=F32).reshape(-1, 4)


def line_pieces(kx, ky) -> int:
    """Pieces per unit of the along coordinate a = -ky u + kx v of a fracture (crack_id): about
    a quarter of the tile long each, a whole number so the pieces tile."""
    return max(1, int(round(1.0 / (0.25 * math.sqrt(kx * kx + ky * ky)))))


def fractures(ctx, inputs, p):
    w, h = ctx.size
    n = w
    s = rng.hash_seed(ctx.seed, p["seed"])
    ux = ((np.arange(w, dtype=F32) + F32(0.5)) / F32(w)).astype(F32)
    uy = ((np.arange(h, dtype=F32) + F32(0.5)) / F32(h)).astype(F32)
    UX, UY = np.meshgrid(ux, uy, indexing="xy")
    wig = F32(p["wiggle"])
    mode = p["mode"]
    k_r, pcs = CK.strength(p["rough"]), CK.pieces(p["width"], n)
    wf0 = 4 * int(p["scale"]) if mode == "network" else 8
    nw = noise(rng.hash_seed(s, 6), UX, UY, wf0, 2, n)
    hw_main = (F32(0.5) * F32(p["width"]) * (F32(1.0) - F32(p["width_var"]) * (F32(0.5) + F32(0.5) * nw))).astype(F32)       # texels
    QX, QY = UX, UY                                                  # the crooked centre lines
    if k_r > 0:
        f, amp = (4 * int(p["scale"]), F32(F32(0.16) / F32(int(p["scale"])))) if mode == "network" else (32, F32(0.012))
        bx, by = CK.bend(s, UX, UY, f, n)
        QX, QY = (UX + k_r * amp * bx).astype(F32), (UY + k_r * amp * by).astype(F32)
        hw_main = (hw_main * CK.opening(s, UX, UY, wf0 // 2, k_r, n)).astype(F32)
    if mode == "network":
        S = int(p["scale"])
        a = F32(F32(0.25) * wig / F32(S))
        wx = (noise(rng.hash_seed(s, 1), UX, UY, 2 * S, 2, n) * a).astype(F32)
        wy = (noise(rng.hash_seed(s, 2), UX, UY, 2 * S, 2, n) * a).astype(F32)
        dm, _, ki, ja, _, ox, oy, depth = voronoi(rng.hash_seed(s, 3), ((QX + wx) * F32(S)).astype(F32), ((QY + wy) * F32(S)).astype(F32),
                                                  S, 1.0, full=True, walls=(UX, UY, n, hw_main, pcs, k_r))
        dmain = (dm / F32(S)).astype(F32)
        plate = (ki + U32(1)).astype(U32)
        crack = (U32(1) + np.minimum(ki, ja) * U32(S * S) + np.maximum(ki, ja)).astype(U32)
        uvx, uvy = ox, oy
        rf0 = max(S, 2)
    else:
        dmain = np.full(UX.shape, DIST_MAX, F32)
        depth = np.zeros(UX.shape, F32)
        plate = np.ones(UX.shape, U32)
        crack = np.ones(UX.shape, U32)
        uvx = np.zeros(UX.shape, F32)
        uvy = np.zeros(UX.shape, F32)
        amp0 = F32(F32(0.12) * wig)
        for k, (kx, ky, ph, _) in enumerate(line_table(ctx, p)):
            sn = rng.hash_seed(rng.hash_seed(s, 100 + k), 7)
            amp = F32(amp0 * np.sqrt(F32(kx) * F32(kx) + F32(ky) * F32(ky)))

            def nz(x, y):
                return (amp * noise(sn, _wrap01(x), _wrap01(y), 2, 5, n, F32(0.6))).astype(F32)

            # exact gradient of the linear part, a central difference of the noise term only
            # (see the WGSL: differencing g itself made the fracture choice device-sensitive)
            g0 = (F32(kx) * QX + F32(ky) * QY + F32(ph) + nz(QX, QY)).astype(F32)
            gx = (F32(kx) + (nz(QX + FD_H, QY) - nz(QX - FD_H, QY)) / (F32(2.0) * FD_H)).astype(F32)
            gy = (F32(ky) + (nz(QX, QY + FD_H) - nz(QX, QY - FD_H)) / (F32(2.0) * FD_H)).astype(F32)
            gl = np.maximum(np.sqrt(gx * gx + gy * gy), F32(0.2)).astype(F32)
            side = (g0 - np.floor(g0 + F32(0.5))).astype(F32)
            d = (np.abs(side) / gl).astype(F32)
            wl, wide = (F32(1.0), F32(0.0)), F32(1.0)
            if k_r > 0:
                wl = CK.wall(np.where(side < 0, rng.hash_seed(sn, 32), rng.hash_seed(sn, 31)), UX, UY, pcs, k_r, n)
                wide = F32(F32(1.0) + min(k_r, F32(1.0)) * (F32(0.8) * rng.u01(rng.hash2(sn, 2, 0)) - F32(0.4)))
            depth = np.maximum(depth, CK.broken((d * F32(n)).astype(F32), (hw_main * wide).astype(F32), wl)).astype(F32)
            # crack_id: fracture k, piece along it (a quarter of the tile long, whole pieces per tile)
            al = (F32(-ky) * QX + F32(kx) * QY).astype(F32)
            m = line_pieces(int(kx), int(ky))
            piece = (np.floor(((al - np.floor(al)).astype(F32) * F32(m)).astype(F32))
                     .astype(np.int64) % m).astype(U32)
            win = d < dmain
            crack = np.where(win, U32(1 + 16 * k) + piece, crack).astype(U32)
            dmain = np.where(win, d, dmain).astype(F32)
        rf0 = 4
    dist = dmain
    br = float(p["branches"])
    if br > 0.0:
        D = int(p["detail"])
        a2 = F32(F32(0.15) * wig / F32(D))
        vx = (noise(rng.hash_seed(s, 4), UX, UY, 2 * D, 2, n) * a2).astype(F32)
        vy = (noise(rng.hash_seed(s, 5), UX, UY, 2 * D, 2, n) * a2).astype(F32)
        rn = noise(rng.hash_seed(s, 9), UX, UY, rf0, 2, n)
        rt = np.clip((F32(0.5) + F32(0.5) * rn + (F32(br) - F32(0.5)) - F32(0.35)) / F32(0.3),
                     F32(0.0), F32(1.0)).astype(F32)
        region = (rt * rt * (F32(3.0) - F32(2.0) * rt)).astype(F32)
        hw_sec = (hw_main * F32(p["branch_width"]) * region).astype(F32)
        _, dk, si, _, sj, _, _, sec = voronoi(rng.hash_seed(s, 8), ((QX + vx) * F32(D)).astype(F32), ((QY + vy) * F32(D)).astype(F32),
                                              D, BRANCH_KEEP, full=True, walls=(UX, UY, n, hw_sec, 2 * pcs, k_r))
        dsec = (dk / F32(D)).astype(F32)
        if mode == "lines":
            reach = max(F32(p["reach"]) / F32(n), F32(1e-6))
            t = np.clip(dmain / F32(reach), F32(0.0), F32(1.0)).astype(F32)
            fade = (F32(1.0) - t * t * (F32(3.0) - F32(2.0) * t)).astype(F32)
        else:
            fade = np.ones_like(dsec)
        sec = (BRANCH_DEPTH * fade * sec).astype(F32)
        depth = np.maximum(depth, sec).astype(F32)
        dse = (dsec / np.maximum(fade * region, F32(1e-3))).astype(F32)
        sec_id = (U32(SEC_BASE + 1) + np.minimum(si, sj) * U32(D * D) + np.maximum(si, sj)).astype(U32)
        crack = np.where(dse < dist, sec_id, crack).astype(U32)
        dist = np.minimum(dist, dse).astype(F32)
    dist = np.clip(dist, F32(0.0), DIST_MAX).astype(F32)
    if k_r > 0:
        depth = np.clip(depth * CK.grit(s, UX, UY, pcs, k_r, n), F32(0.0), F32(1.0)).astype(F32)
    m = inputs.get("mask")
    if m is not None:
        depth = (depth * np.clip(m.astype(F32), F32(0.0), F32(1.0))).astype(F32)
    uv = np.stack([uvx, uvy], axis=-1).astype(F32)
    return {"depth": depth, "dist": dist, "id": plate, "crack_id": crack, "uv": uv}
