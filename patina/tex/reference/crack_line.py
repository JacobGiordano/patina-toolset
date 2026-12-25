"""crack_line: one crack between two chosen points (a wall, a slab), or one crack in each of a chosen
number of grid cells (cracked floor tiles), with wiggle, width changes, tapered ends and side
branches. Mirror of pattern/crack_line.wgsl.

Geometry (host, float64, written to the table as float32; the shader only draws):

- The cell grid is ``count`` = (nx, ny). With (1, 1) the cell is the whole tile, ``start``/``end`` are
  tile coordinates (0..1, x right, y down; outside 0..1 is fine) and the crack is drawn on the torus,
  so a crack that runs over the tile edge continues on the other side (a strip, material(tile="x"),
  only wraps across). With more cells ``start``/``end`` are coordinates inside each cell (0..1 of the
  cell), the cells sit like ``tiles(count=(nx, ny), align=align)`` (row_offset 0), and each crack is
  cut at its cell's border: cracks stay inside their tile.
- ``chance``: exactly K = round(chance * nx * ny) cells get a crack (K >= 1 when chance > 0), the K
  with the smallest u01(hash2(s, cx, cy)) (ties: lower cell index first); a predictable count.
- ``jitter``: each crack's two end points move by up to jitter * 0.3 of the cell, per cell.
- The main path has N_MAIN segments. Its point at t in [0, 1] is start + t (end - start) plus a sideways
  offset wiggle * 0.12 * L * sum_o 0.5^o (2 vn(o, t f_o) - 1) * env(t), f_o = 3 * 2^o for five
  octaves (vn: 1D value noise with smoothstep between hashed integers), env(t) = min(1, t / 0.12,
  (1 - t) / 0.12): both ends stay exactly at start and end. L is the crack's length in tile units.
- Width factor along the main path: (1 - 0.8 width_var vn(6 t)) * (1 - taper (1 - smooth(min(t, 1 - t)
  / 0.3))): the ends narrow to (1 - taper) of the width.
- ``branches`` side cracks per crack, each N_BRANCH segments: start at t0 in [0.15, 0.85] on the main
  path, leave it at 25-60 degrees to a random side, branch_length * (0.5..1) long, wiggle like the
  main path; width from 0.8 of the main width at t0 to 0.15 of that at the tip. Their ``along`` is t0.

Table (vec4 rows): row 0 = (nx, ny, K, segments per crack S); rows 1 .. nx*ny = (slot or -1, 0, 0, 0)
per cell (row-major); then per slot S segments of two rows: (ax, ay, bx, by) in cell coordinates and
(wa, wb, along_a, along_b) with w the width factor.

Drawing (per texel, shader and reference): the texel's cell (and its position q in cell
coordinates) from the grid; no crack there -> depth 0, dist 0.5, along 0, id 0. Otherwise, for each
segment (and, with count (1, 1), each of the 3 x 3 (strip: 3 x 1) torus copies), the distance d from
q to the segment in tile units (cell coordinates scaled by (1 / nx, 1 / ny)) and the segment's width
factor and along at the closest point. depth = max over segments of st * clamp(1 - d_tex / hw), hw =
max(hw_tex, MIN_HW), hw_tex = 0.5 * width * wf (texels), st = min(hw_tex / MIN_HW, 1) (a crack under
2 texels is drawn 2 texels wide and fainter, so the average does not change with size). dist = the
smallest d (tile widths, up to 0.5). along = along of the segment giving the depth, 0 where depth is 0. id
= 1 + the cell index where the cell has a crack (the whole cell), else 0.

rough (k = 2 x rough, reference/crack.py): the position q is bent by a noise that goes on from the path's own wander down to
the texel (16 bends per crack length and finer), the width opens and closes, each side has its own broken wall, and the depth
gets grit. 0 = the plain V groove.
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference import crack as CK
from patina.tex.reference import rng

F32 = np.float32
N_MAIN = 96
N_BRANCH = 10
N_SUB = 6
DIST_MAX = 0.5
ALIGNS = ("center", "edge")
ALIGN_ORIGIN = {"center": 0.5, "edge": 0.0}


# The host geometry is vectorised over the points of a path (sheet speed fix: the scalar loops took
# 0.3-0.7 s per evaluation for a 4 x 4 grid of cracks). It must give the same table bit for bit as the
# original scalar code (kept in tests/test_crack_table_speed.py, which compares the tables). That code
# mixed Python floats (float64 maths) with numpy float32 scalars from the hashes, and NumPy 2 computes
# float32 op Python float in float32 (NEP 50: the Python float is "weak"). The per-cell and per-branch
# scalars below are still computed by the original scalar code; the per-point values are _V arrays that
# remember which of the two kinds each value was and follow the same promotion.


class _V:
    """An array of values that were all Python floats (``f32`` False: float64 maths) or all numpy float32
    scalars (``f32`` True) in the scalar code. Arithmetic follows NumPy 2's scalar promotion: if either
    side is float32 the other is converted to float32 first (as a weak Python float is) and the
    operation is done in float32; otherwise in float64."""

    __slots__ = ("a", "f32")
    __array_ufunc__ = None          # numpy scalars defer to the reflected operators below

    def __init__(self, a, f32: bool):
        self.a, self.f32 = a, f32

    @staticmethod
    def of(x) -> "_V":
        if isinstance(x, _V):
            return x
        if isinstance(x, np.ndarray):
            return _V(x, x.dtype == F32)
        if isinstance(x, (np.float32, F32)):
            return _V(F32(x), True)
        return _V(np.float64(x), False)        # Python float or int

    def _op(self, other, f, swap=False):
        x, y = (_V.of(other), self) if swap else (self, _V.of(other))
        if x.f32 or y.f32:
            return _V(f(np.asarray(x.a, F32) if not x.f32 else x.a, np.asarray(y.a, F32) if not y.f32 else y.a),
                      True)
        return _V(f(np.asarray(x.a, np.float64), np.asarray(y.a, np.float64)), False)

    def __add__(self, o): return self._op(o, np.add)
    def __radd__(self, o): return self._op(o, np.add, True)
    def __sub__(self, o): return self._op(o, np.subtract)
    def __rsub__(self, o): return self._op(o, np.subtract, True)
    def __mul__(self, o): return self._op(o, np.multiply)
    def __rmul__(self, o): return self._op(o, np.multiply, True)
    def __truediv__(self, o): return self._op(o, np.true_divide)

    def __neg__(self):
        return _V(np.negative(self.a), self.f32)

    def __getitem__(self, k):
        return _V(self.a[k], self.f32)

    def f32_table(self) -> np.ndarray:
        """As the table stores it: float32 values as they are, Python floats rounded to float32."""
        return np.asarray(self.a, F32) if not self.f32 else self.a


_M32 = 0xFFFFFFFF


def _lowbias32_int(x: int) -> int:
    x ^= x >> 16
    x = (x * 0x7FEB352D) & _M32
    x ^= x >> 15
    x = (x * 0x846CA68B) & _M32
    return x ^ (x >> 16)


def _u01_hash2_int(s: int, x: int, y: int):
    """``rng.u01(rng.hash2(s, x, y))`` for scalar non-negative ints, in Python integers (the same uint32
    maths, without numpy's per-scalar overhead); a numpy float32 like rng.u01's (h >> 8 has at most 24
    bits, so the float32 value is exact)."""
    h = _lowbias32_int(_lowbias32_int((s ^ x) & _M32) ^ ((y * 0x85EBCA6B) & _M32))
    return F32((h >> 8) * (1.0 / 16777216.0))


def _vn(s: int, k: int, x: float, jagged: float = 0.0) -> float:
    """1D value noise in [0, 1): hashed values at integers, smoothstep->linear blend by jagged."""
    i = math.floor(x)
    f = x - i
    a = _u01_hash2_int(int(s), k, i & 0xFFFFFFFF)
    b = _u01_hash2_int(int(s), k, (i + 1) & 0xFFFFFFFF)
    fs = f * f * (3.0 - 2.0 * f)
    w = fs if jagged <= 0.0 else (fs + (f - fs) * jagged)
    return float(a + (b - a) * w)


def _sway(s: int, t: float, jagged: float = 0.0) -> float:
    acc, amp = 0.0, 1.0
    octs = 5 if jagged <= 0.0 else 7
    for o in range(octs):
        w = 1.0 if o < 5 else jagged * 1.4
        acc += (amp * w) * (2.0 * _vn(s, 10 + o, t * 3.0 * 2 ** o, jagged) - 1.0)
        amp *= 0.5 if o < 4 else (0.5 + 0.15 * jagged)
    env = min(1.0, t / 0.12, (1.0 - t) / 0.12)
    return acc * max(env, 0.0)


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _vn_v(s, k: int, x: np.ndarray, jagged: float = 0.0) -> np.ndarray:
    """_vn at float64 points x (Python floats in the scalar code): the float32 blend with the weight
    converted to float32, as float32 + float32 * Python float is."""
    i = np.floor(x)
    f = x - i
    ii = i.astype(np.int64)
    a = rng.u01(rng.hash2(s, k, (ii & 0xFFFFFFFF).astype(np.uint32)))
    b = rng.u01(rng.hash2(s, k, ((ii + 1) & 0xFFFFFFFF).astype(np.uint32)))
    fs = f * f * (3.0 - 2.0 * f)
    w = fs if jagged <= 0.0 else (fs + (f - fs) * jagged)
    return (a + (b - a) * w.astype(F32)).astype(np.float64)


def _sway_v(s, t: np.ndarray, jagged: float = 0.0) -> np.ndarray:
    """_sway at float64 points t (Python floats in the scalar code); ``s`` may be a column of seeds (one
    row per path)."""
    acc, amp = np.zeros(np.broadcast_shapes(np.shape(s), t.shape)), 1.0
    octs = 5 if jagged <= 0.0 else 7
    for o in range(octs):
        w = 1.0 if o < 5 else jagged * 1.4
        acc += (amp * w) * (2.0 * _vn_v(s, 10 + o, t * 3.0 * 2 ** o, jagged) - 1.0)
        amp *= 0.5 if o < 4 else (0.5 + 0.15 * jagged)
    env = np.minimum(np.minimum(1.0, t / 0.12), (1.0 - t) / 0.12)
    return acc * np.maximum(env, 0.0)


def _smooth_v(x: np.ndarray) -> np.ndarray:
    x = np.minimum(np.maximum(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def chosen_cells(s: int, nx: int, ny: int, chance: float) -> list[int]:
    """Cell indices (row-major) that get a crack: exactly round(chance * cells), at least 1 if chance > 0."""
    n = nx * ny
    k = int(round(chance * n))
    if chance > 0.0:
        k = max(k, 1)
    idx = np.arange(n, dtype=np.int64)
    keys = rng.u01(rng.hash2(s, (idx % nx).astype(np.uint32), (idx // nx).astype(np.uint32)))
    order = np.lexsort((idx, keys))          # by key, ties by the lower cell index
    return sorted(int(i) for i in order[:k])


def crack_paths(ctx, p) -> tuple[int, int, list[int], list[list[_V]]]:
    """(nx, ny, chosen cells, per chosen cell its segment columns [ax, ay, bx, by, wa, wb, along_a,
    along_b], each a list of _V pieces (main path, then each branch)) in cell coordinates."""
    w = ctx.size[0]
    nx, ny = (int(v) for v in p["count"])
    s = rng.hash_seed(ctx.seed, p["seed"])
    cells = chosen_cells(rng.hash_seed(s, 1), nx, ny, float(p["chance"]))
    wig, wvar, taper = float(p["wiggle"]), float(p["width_var"]), float(p["taper"])
    jagged = float(p.get("jagged", 0.0))
    nb = int(p["branches"])
    nsub = int(p.get("sub_branches", 0))
    blen = float(p["branch_length"]) / w          # Length arrives in texels
    jit = float(p["jitter"])
    tm = np.arange(N_MAIN + 1) / N_MAIN           # i / N_MAIN, as the scalar code's Python floats
    tb = np.arange(N_BRANCH + 1) / N_BRANCH
    tsub = np.arange(N_SUB + 1) / N_SUB
    tm_v, tb_v, tsub_v = _V(tm, False), _V(tb, False), _V(tsub, False)
    # per cell and per branch the scalars, as the scalar code had them
    per_cell, branches, sub_branches = [], [], []
    for c in cells:
        sc = rng.hash_seed(s, 1000 + c)
        ax, ay = float(p["start"][0]), float(p["start"][1])
        bx, by = float(p["end"][0]), float(p["end"][1])
        if jit > 0.0:
            ax += jit * 0.3 * (2 * rng.u01(rng.hash2(sc, 1, 0)) - 1)
            ay += jit * 0.3 * (2 * rng.u01(rng.hash2(sc, 1, 1)) - 1)
            bx += jit * 0.3 * (2 * rng.u01(rng.hash2(sc, 1, 2)) - 1)
            by += jit * 0.3 * (2 * rng.u01(rng.hash2(sc, 1, 3)) - 1)
        # tile units (cells may be wide or tall)
        dx, dy = (bx - ax) / nx, (by - ay) / ny
        L = math.hypot(dx, dy)
        if L < 1e-6:
            dx, L = 1e-6, 1e-6
        ux, uy = dx / L, dy / L                     # direction, tile units
        px, py = -uy, ux

        def main_at(t, sc=sc, ax=ax, ay=ay, dx=dx, dy=dy, L=L, px=px, py=py):
            off = wig * 0.12 * L * _sway(rng.hash_seed(sc, 2), t, jagged)
            return ax / nx + t * dx + off * px, ay / ny + t * dy + off * py   # tile units

        def wf_at(t, sc=sc):
            v = 1.0 - 0.8 * wvar * _vn(rng.hash_seed(sc, 3), 0, 6.0 * t, jagged)
            return v * (1.0 - taper * (1.0 - _smooth(min(t, 1.0 - t) / 0.3)))

        per_cell.append((sc, ax, ay, dx, dy, L, px, py))
        bl_list, sb_list = [], []
        for b in range(nb):
            sb = rng.hash_seed(sc, 200 + b)
            t0 = 0.15 + 0.7 * rng.u01(rng.hash2(sb, 0, 0))
            side = 1.0 if rng.u01(rng.hash2(sb, 0, 1)) < 0.5 else -1.0
            ang = math.radians(25.0 + 35.0 * rng.u01(rng.hash2(sb, 0, 2))) * side
            bl = blen * (0.5 + 0.5 * rng.u01(rng.hash2(sb, 0, 3)))
            ca, sa = math.cos(ang), math.sin(ang)
            vx, vy = ux * ca - uy * sa, ux * sa + uy * ca
            qx, qy = -vy, vx
            ox, oy = main_at(t0)                    # scalar, as before
            w0 = 0.8 * wf_at(t0)
            bl_list.append((sb, t0, bl, vx, vy, qx, qy, ox, oy, w0))
            for j in range(nsub):
                ssb = rng.hash_seed(sb, 50 + j)
                tb0 = 0.2 + 0.6 * float(rng.u01(rng.hash2(ssb, 0, 0)))
                sside = 1.0 if rng.u01(rng.hash2(ssb, 0, 1)) < 0.5 else -1.0
                sang = math.radians(30.0 + 40.0 * float(rng.u01(rng.hash2(ssb, 0, 2)))) * sside
                sbl = bl * (0.35 + 0.4 * float(rng.u01(rng.hash2(ssb, 0, 3))))
                sca, ssa = math.cos(sang), math.sin(sang)
                svx, svy = vx * sca - vy * ssa, vx * ssa + vy * sca
                sqx, sqy = -svy, svx
                boff0 = wig * 0.12 * bl * _sway(rng.hash_seed(sb, 2), tb0, jagged)
                sox = ox + tb0 * bl * vx + boff0 * qx
                soy = oy + tb0 * bl * vy + boff0 * qy
                sw0 = float(w0) * (1.0 - 0.85 * tb0) * 0.75
                sb_list.append((ssb, t0, sbl, svx, svy, sqx, sqy, sox, soy, sw0))
        branches.append(bl_list)
        sub_branches.append(sb_list)
    # the sways and widths of every main path (row per cell) and every branch (row per branch) at once;
    # t is a Python float at those points in the scalar code: float64 maths
    if per_cell:
        s2 = np.array([rng.hash_seed(pc[0], 2) for pc in per_cell], np.uint32)[:, None]
        s3 = np.array([rng.hash_seed(pc[0], 3) for pc in per_cell], np.uint32)[:, None]
        sway_m = _sway_v(s2, tm, jagged)
        v = 1.0 - 0.8 * wvar * _vn_v(s3, 0, 6.0 * tm, jagged)
        wf_m = v * (1.0 - taper * (1.0 - _smooth_v(np.minimum(tm, 1.0 - tm) / 0.3)))
    flat = [br for bl_list in branches for br in bl_list]
    if flat:
        sbs = np.array([rng.hash_seed(br[0], 2) for br in flat], np.uint32)[:, None]
        sway_b = _sway_v(sbs, tb, jagged)
    flat_sub = [sr for sb_list in sub_branches for sr in sb_list]
    if flat_sub:
        ssbs = np.array([rng.hash_seed(sr[0], 2) for sr in flat_sub], np.uint32)[:, None]
        sway_sub = _sway_v(ssbs, tsub, jagged)
    out = []
    k = 0
    ks = 0
    for ci, (sc, ax, ay, dx, dy, L, px, py) in enumerate(per_cell):
        off = wig * 0.12 * L * _V(sway_m[ci], False)
        mx = _V.of(ax / nx) + tm_v * dx + off * px
        my = _V.of(ay / ny) + tm_v * dy + off * py
        wfs = _V(wf_m[ci], False)
        cols = [[mx[:-1]], [my[:-1]], [mx[1:]], [my[1:]], [wfs[:-1]], [wfs[1:]], [tm_v[:-1]], [tm_v[1:]]]
        for sb, t0, bl, vx, vy, qx, qy, ox, oy, w0 in branches[ci]:
            boff = wig * 0.12 * bl * _V(sway_b[k], False)
            k += 1
            bpx = _V.of(ox) + tb_v * bl * vx + boff * qx
            bpy = _V.of(oy) + tb_v * bl * vy + boff * qy
            wb = _V.of(w0) * (1 - 0.85 * tb_v)
            t0s = _V.of(np.full(N_BRANCH, t0, dtype=F32 if isinstance(t0, np.floating) else np.float64))
            for col, piece in zip(cols, (bpx[:-1], bpy[:-1], bpx[1:], bpy[1:], wb[:-1], wb[1:], t0s, t0s)):
                col.append(piece)
        for ssb, t0, sbl, svx, svy, sqx, sqy, sox, soy, sw0 in sub_branches[ci]:
            soff = wig * 0.12 * sbl * _V(sway_sub[ks], False)
            ks += 1
            spx = _V.of(sox) + tsub_v * sbl * svx + soff * sqx
            spy = _V.of(soy) + tsub_v * sbl * svy + soff * sqy
            sw = _V.of(sw0) * (1 - 0.90 * tsub_v)
            t0s = _V.of(np.full(N_SUB, t0, dtype=F32 if isinstance(t0, np.floating) else np.float64))
            for col, piece in zip(cols, (spx[:-1], spy[:-1], spx[1:], spy[1:], sw[:-1], sw[1:], t0s, t0s)):
                col.append(piece)
        # back to cell coordinates
        for j, kk in ((0, nx), (1, ny), (2, nx), (3, ny)):
            cols[j] = [piece * kk for piece in cols[j]]
        out.append(cols)
    return nx, ny, cells, out


def crack_table(ctx, p) -> np.ndarray:
    nx, ny, cells, paths = crack_paths(ctx, p)
    S = N_MAIN + N_BRANCH * int(p["branches"]) + N_SUB * int(p["branches"]) * int(p.get("sub_branches", 0))
    head = np.zeros((1 + nx * ny, 4), F32)
    head[0] = (float(nx), float(ny), float(len(cells)), float(S))
    head[1:, 0] = -1.0
    for i, c in enumerate(cells):
        head[1 + c, 0] = float(i)
    parts = [head]
    for cols in paths:
        seg = np.empty((S, 8), F32)
        for j, col in enumerate(cols):
            seg[:, j] = np.concatenate([np.atleast_1d(piece.f32_table()) for piece in col])
        parts.append(seg.reshape(-1, 4))
    return np.concatenate(parts)


def crack_line(ctx, inputs, p, strip: bool = False):
    w, h = ctx.size
    tab = crack_table(ctx, p)
    nx, ny, K, S = (int(v) for v in tab[0])
    width = F32(p["width"])                       # texels
    origin = F32(0.0) if (nx == 1 and ny == 1) else F32(ALIGN_ORIGIN[p["align"]])
    ux = ((np.arange(w, dtype=F32) + F32(0.5)) / F32(w)).astype(F32)
    uy = ((np.arange(h, dtype=F32) + F32(0.5)) / F32(h)).astype(F32)
    U, V = np.meshgrid(ux, uy)
    gx = (U * F32(nx) - origin).astype(F32)
    gy = (V * F32(ny) - origin).astype(F32)
    cx = np.floor(gx).astype(np.int64)
    cy = np.floor(gy).astype(np.int64)
    qx = (gx - cx).astype(F32)
    qy = (gy - cy).astype(F32)
    cx %= nx
    cy %= ny
    cell = cy * nx + cx
    slots = tab[1:1 + nx * ny, 0].astype(np.int64)
    slot = slots[cell]
    depth = np.zeros((h, w), F32)
    dist = np.full((h, w), F32(DIST_MAX), F32)
    along = np.zeros((h, w), F32)
    idv = np.where(slot >= 0, cell + 1, 0).astype(np.uint32)
    wrap = nx == 1 and ny == 1
    offs = [(ox, oy) for oy in ((0,) if strip else (-1, 0, 1)) for ox in (-1, 0, 1)] if wrap else [(0, 0)]
    sxf, syf = F32(1.0 / nx), F32(1.0 / ny)
    base = 1 + nx * ny
    kr, pcs = CK.strength(p.get("rough", 0.0)), CK.pieces(width, w)
    seed = rng.hash_seed(ctx.seed, p["seed"])
    if kr > 0:
        rx, ry = (F32(p["end"][i]) - F32(p["start"][i]) for i in (0, 1))
        run = max(F32(np.sqrt(F32(rx * sxf) * F32(rx * sxf) + F32(ry * syf) * F32(ry * syf))), F32(0.02))
        fb = min(max(int(F32(16.0) / run + F32(0.5)), 8), 512)
        amp = F32(kr * run * (F32(0.008) + F32(0.028) * F32(p["wiggle"])))
    for k in range(K):
        m = slot == k
        if not m.any():
            continue
        Qx, Qy = qx[m], qy[m]
        dep = depth[m]
        dis = np.full(Qx.shape, F32(np.inf), F32)
        alo = along[m]
        half, wall_a, wall_b = F32(0.5) * width, (F32(1.0), F32(0.0)), (F32(1.0), F32(0.0))
        if kr > 0:
            key, Um, Vm = rng.hash_seed(seed, 177 + k), U[m], V[m]
            bx, by = CK.bend(key, Um, Vm, fb, w)
            Qx, Qy = (Qx + amp * bx / sxf).astype(F32), (Qy + amp * by / syf).astype(F32)
            half = (half * CK.opening(key, Um, Vm, max(fb // 4, 2), kr, w)).astype(F32)
            wall_a, wall_b = (CK.wall(rng.hash_seed(key, i), Um, Vm, pcs, kr, w) for i in (1, 2))
        for j in range(S):
            r0 = tab[base + 2 * (k * S + j)]
            r1 = tab[base + 2 * (k * S + j) + 1]
            for ox, oy in offs:
                ax, ay = F32(r0[0] + F32(ox)), F32(r0[1] + F32(oy))
                bx, by = F32(r0[2] + F32(ox)), F32(r0[3] + F32(oy))
                ex, ey = (bx - ax) * sxf, (by - ay) * syf          # tile units
                vx, vy = (Qx - ax) * sxf, (Qy - ay) * syf
                ee = ex * ex + ey * ey
                t = np.clip((vx * ex + vy * ey) / max(ee, F32(1e-12)), F32(0), F32(1)).astype(F32)
                dx_ = vx - t * ex
                dy_ = vy - t * ey
                d = np.sqrt(dx_ * dx_ + dy_ * dy_).astype(F32)
                wf = (r1[0] + (r1[1] - r1[0]) * t).astype(F32)
                left = (ex * dy_ - ey * dx_) >= F32(0.0)
                if float(p.get("spall", 0.0)) > 0.0:
                    sp = F32(p["spall"])
                    side_b = np.where(left, np.uint32(1), np.uint32(2))
                    cs = rng.hash_seed(rng.hash_seed(ctx.seed, p["seed"]), np.uint32(77 + k))
                    pos_s = (F32(j) + t) * F32(3.0)
                    pi0 = np.floor(pos_s).astype(np.uint32)
                    pfr = (pos_s - np.floor(pos_s)).astype(F32)
                    c0 = rng.u01(rng.hash3(cs, side_b, pi0, np.uint32(1))).astype(F32)
                    c1 = rng.u01(rng.hash3(cs, side_b, pi0 + np.uint32(1), np.uint32(1))).astype(F32)
                    ch = (c0 + (c1 - c0) * pfr).astype(F32)
                    wf = (wf * np.maximum(F32(0.25), F32(1.0) + sp * (ch * F32(1.6) - F32(0.55)))).astype(F32)
                la = (r1[2] + (r1[3] - r1[2]) * t).astype(F32)
                wall = tuple(np.where(left, a_, b_) for a_, b_ in zip(wall_a, wall_b)) if kr > 0 else wall_a
                v = CK.broken((d * F32(w)).astype(F32), (half * wf).astype(F32), wall)
                up = v > dep
                dep = np.where(up, v, dep)
                alo = np.where(up, la, alo)
                dis = np.minimum(dis, d)
        if kr > 0:
            dep = np.clip(dep * CK.grit(key, Um, Vm, pcs, kr, w), F32(0.0), F32(1.0)).astype(F32)
        depth[m] = dep
        dist[m] = np.minimum(dis, F32(DIST_MAX))
        along[m] = alo
    return {"depth": depth, "dist": dist, "along": along, "id": idv}
