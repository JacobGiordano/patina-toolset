"""numpy reference for distance and bevel: periodic jump flooding (1+JFA).

Seeds are texels with mask >= 0.5 (target "on") or < 0.5 (target "off"). Each
texel keeps the integer coordinate of its nearest seed found so far; a pass with
step s looks at the 3 x 3 texels p + (dx, dy) * s (wrapped, rows outer, columns
inner, own texel included) and keeps a candidate only if its squared periodic
distance is strictly smaller. Passes: 1, then N/2, N/4, ..., 1, then 2, 1
(1+JFA+2: plain 1+JFA was off by up to 2.4 texels on the disc test at 128 px; the
two extra passes made it exact there, for 2 more cheap passes). All
distance maths is integer, so this mirror is bit-exact with the shaders.
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference.spatial import F32, roll_get, wrap_delta

NO_SEED_DISTANCE = F32(math.sqrt(0.5))   # farthest point on a periodic unit tile


def jfa_steps(n: int) -> list[int]:
    steps = [1]
    s = n // 2
    while s >= 1:
        steps.append(s)
        s //= 2
    if n >= 4:
        steps += [2, 1]
    return steps


def jfa_seeds(mask: np.ndarray, target: str):
    """(sy, sx) int64 arrays of nearest-seed coordinates (-1 = none yet)."""
    m = np.asarray(mask, dtype=F32)
    seed = m >= F32(0.5) if target == "on" else m < F32(0.5)
    h, w = m.shape
    Y, X = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    sy = np.where(seed, Y, -1).astype(np.int64)
    sx = np.where(seed, X, -1).astype(np.int64)
    for s in jfa_steps(max(h, w)):
        best = np.full((h, w), np.iinfo(np.int64).max, dtype=np.int64)
        by = np.full((h, w), -1, dtype=np.int64)
        bx = np.full((h, w), -1, dtype=np.int64)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                cy = roll_get(sy, dy * s, dx * s)
                cx = roll_get(sx, dy * s, dx * s)
                ddy = wrap_delta(Y - cy, h)
                ddx = wrap_delta(X - cx, w)
                d2 = ddx * ddx + ddy * ddy
                better = (cx >= 0) & (d2 < best)
                best = np.where(better, d2, best)
                by = np.where(better, cy, by)
                bx = np.where(better, cx, bx)
        sy, sx = by, bx
    return sy, sx


def seed_d2(sy, sx):
    h, w = sy.shape
    Y, X = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    ddy = wrap_delta(Y - sy, h)
    ddx = wrap_delta(X - sx, w)
    return (ddx * ddx + ddy * ddy), sx >= 0


def distance(ctx, inputs, params):
    sy, sx = jfa_seeds(inputs["mask"], params["target"])
    d2, ok = seed_d2(sy, sx)
    d = np.sqrt(d2.astype(F32)) / F32(ctx.size[0])
    return {"out": np.where(ok, d, NO_SEED_DISTANCE).astype(F32)}


def bevel_profile(t: np.ndarray, profile: str) -> np.ndarray:
    t = np.asarray(t, dtype=F32)
    if profile == "smooth":
        return t * t * (F32(3.0) - F32(2.0) * t)
    if profile == "round":
        return np.sqrt(t * (F32(2.0) - t))
    return t


def bevel(ctx, inputs, params):
    sy, sx = jfa_seeds(inputs["mask"], "off")
    d2, ok = seed_d2(sy, sx)
    w = max(F32(params["width"]), F32(1e-6))
    t = np.clip((np.sqrt(d2.astype(F32)) - F32(0.5)) / w, F32(0.0), F32(1.0))
    t = np.where(ok, t, F32(1.0))
    return {"out": bevel_profile(t, params["profile"]).astype(F32)}
