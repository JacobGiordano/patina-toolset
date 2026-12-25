"""Sheet speed fix: crack_line's vectorised host table must equal the original scalar loops bit for bit.

The original _vn / _sway / chosen_cells / crack_paths / crack_table are kept here as the reference."""

import math

import numpy as np
import pytest

from patina.core.registry import Context
from patina.tex.reference import crack_line as R
from patina.tex.reference import rng

N_MAIN, N_BRANCH = R.N_MAIN, R.N_BRANCH
F32 = np.float32


def _vn(s: int, k: int, x: float) -> float:
    """1D value noise in [0, 1): hashed values at integers, smoothstep between."""
    i = math.floor(x)
    f = x - i
    a = rng.u01(rng.hash2(s, k, i & 0xFFFFFFFF))
    b = rng.u01(rng.hash2(s, k, (i + 1) & 0xFFFFFFFF))
    f = f * f * (3.0 - 2.0 * f)
    return float(a + (b - a) * f)


def _sway(s: int, t: float) -> float:
    acc, amp = 0.0, 1.0
    for o in range(5):
        acc += amp * (2.0 * _vn(s, 10 + o, t * 3.0 * 2 ** o) - 1.0)
        amp *= 0.5
    env = min(1.0, t / 0.12, (1.0 - t) / 0.12)
    return acc * max(env, 0.0)


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def chosen_cells_loop(s: int, nx: int, ny: int, chance: float) -> list[int]:
    """Cell indices (row-major) that get a crack: exactly round(chance * cells), at least 1 if chance > 0."""
    n = nx * ny
    k = int(round(chance * n))
    if chance > 0.0:
        k = max(k, 1)
    keys = sorted((rng.u01(rng.hash2(s, i % nx, i // nx)), i) for i in range(n))
    return sorted(i for _, i in keys[:k])


def crack_paths_loop(ctx, p) -> tuple[int, int, list[int], list[list[tuple]]]:
    """(nx, ny, chosen cells, per chosen cell its segments [(ax, ay, bx, by, wa, wb, along_a, along_b)])
    in cell coordinates."""
    w = ctx.size[0]
    nx, ny = (int(v) for v in p["count"])
    s = rng.hash_seed(ctx.seed, p["seed"])
    cells = chosen_cells_loop(rng.hash_seed(s, 1), nx, ny, float(p["chance"]))
    wig, wvar, taper = float(p["wiggle"]), float(p["width_var"]), float(p["taper"])
    nb = int(p["branches"])
    blen = float(p["branch_length"]) / w          # Length arrives in texels
    jit = float(p["jitter"])
    out = []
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
            off = wig * 0.12 * L * _sway(rng.hash_seed(sc, 2), t)
            return ax / nx + t * dx + off * px, ay / ny + t * dy + off * py   # tile units

        def wf_at(t, sc=sc):
            v = 1.0 - 0.8 * wvar * _vn(rng.hash_seed(sc, 3), 0, 6.0 * t)
            return v * (1.0 - taper * (1.0 - _smooth(min(t, 1.0 - t) / 0.3)))

        segs = []
        pts = [main_at(i / N_MAIN) for i in range(N_MAIN + 1)]
        wfs = [wf_at(i / N_MAIN) for i in range(N_MAIN + 1)]
        for i in range(N_MAIN):
            segs.append((pts[i], pts[i + 1], wfs[i], wfs[i + 1], i / N_MAIN, (i + 1) / N_MAIN))
        for b in range(nb):
            sb = rng.hash_seed(sc, 200 + b)
            t0 = 0.15 + 0.7 * rng.u01(rng.hash2(sb, 0, 0))
            side = 1.0 if rng.u01(rng.hash2(sb, 0, 1)) < 0.5 else -1.0
            ang = math.radians(25.0 + 35.0 * rng.u01(rng.hash2(sb, 0, 2))) * side
            bl = blen * (0.5 + 0.5 * rng.u01(rng.hash2(sb, 0, 3)))
            ca, sa = math.cos(ang), math.sin(ang)
            vx, vy = ux * ca - uy * sa, ux * sa + uy * ca
            qx, qy = -vy, vx
            ox, oy = main_at(t0)
            w0 = 0.8 * wf_at(t0)
            bp = []
            for i in range(N_BRANCH + 1):
                t = i / N_BRANCH
                off = wig * 0.12 * bl * _sway(rng.hash_seed(sb, 2), t)
                bp.append((ox + t * bl * vx + off * qx, oy + t * bl * vy + off * qy))
            for i in range(N_BRANCH):
                ta, tb = i / N_BRANCH, (i + 1) / N_BRANCH
                segs.append((bp[i], bp[i + 1], w0 * (1 - 0.85 * ta), w0 * (1 - 0.85 * tb), t0, t0))
        # back to cell coordinates
        out.append([(a[0] * nx, a[1] * ny, b_[0] * nx, b_[1] * ny, wa, wb, la, lb)
                    for a, b_, wa, wb, la, lb in segs])
    return nx, ny, cells, out


def crack_table_loop(ctx, p) -> np.ndarray:
    nx, ny, cells, paths = crack_paths_loop(ctx, p)
    S = N_MAIN + N_BRANCH * int(p["branches"])
    rows = [(float(nx), float(ny), float(len(cells)), float(S))]
    slot = {c: i for i, c in enumerate(cells)}
    rows += [(float(slot.get(i, -1)), 0.0, 0.0, 0.0) for i in range(nx * ny)]
    for segs in paths:
        for ax, ay, bx, by, wa, wb, la, lb in segs:
            rows.append((ax, ay, bx, by))
            rows.append((wa, wb, la, lb))
    return np.asarray(rows, dtype=F32).reshape(-1, 4)




def _params(rs):
    nx, ny = int(rs.integers(1, 9)), int(rs.integers(1, 9))
    return {"count": (nx, ny), "seed": int(rs.integers(0, 1000)), "chance": float(rs.choice([0.0, 0.01, 0.3, 1.0, rs.random()])),
            "wiggle": float(rs.random() * 1.5), "width_var": float(rs.random()), "taper": float(rs.random()),
            "branches": int(rs.integers(0, 5)), "branch_length": float(rs.random() * 60.0),
            "jitter": float(rs.choice([0.0, rs.random()])), "start": (float(rs.uniform(-0.5, 1.5)), float(rs.uniform(-0.5, 1.5))),
            "end": (float(rs.uniform(-0.5, 1.5)), float(rs.uniform(-0.5, 1.5))), "width": 3.0, "align": "edge"}


def test_crack_table_matches_the_loops():
    rs = np.random.default_rng(42)
    for case in range(200):
        p = _params(rs)
        if case == 0:
            p["start"], p["end"], p["jitter"] = (0.5, 0.5), (0.5, 0.5), 0.0      # zero length
        size = int(rs.choice([64, 256, 512, 1024]))
        ctx = Context(size=(size, size), seed=int(rs.integers(0, 2 ** 32, dtype=np.uint64)))
        a = R.crack_table(ctx, p)
        b = crack_table_loop(ctx, p)
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), (case, p)


@pytest.mark.parametrize("nx, ny", [(1, 1), (4, 4), (3, 7), (16, 16)])
def test_chosen_cells_match_the_loop(nx, ny):
    for s in range(20):
        for chance in (0.0, 0.01, 0.25, 0.5, 0.99, 1.0):
            assert R.chosen_cells(s, nx, ny, chance) == chosen_cells_loop(s, nx, ny, chance)


def test_integer_hash_matches_rng():
    rs = np.random.default_rng(5)
    for _ in range(2000):
        s, x, y = (int(v) for v in rs.integers(0, 2 ** 32, 3, dtype=np.uint64))
        a = R._u01_hash2_int(s, x, y)
        b = rng.u01(rng.hash2(np.uint32(s), x, y))
        assert type(a) is type(b) and a.tobytes() == b.tobytes()
