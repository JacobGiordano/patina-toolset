"""numpy reference for weather (patina/tex/wgsl/filter/weather_*.wgsl): dirt, rain runs and wear, read from a height.

1. geo: the height against itself blurred over ``scale`` and over five times that gives small hollows (joints, pits),
   broad hollows (a sunk panel, the foot of a ledge) and ledges (the ground just above lies higher, and it
   stays back further down: a joint is no ledge). Everything is
   divided by the typical difference in this height (its 70 % quantile, x / (|x| + q)), so the height's unit, 0..1 or
   centimetres, does not matter.
2. field, fall: overhangs feed rain runs, all but the heads of deep openings, whose drips never touch the back. Each column of
   ``run_width`` has its own fade, about ``run_length`` on average; below the ledge itself a broad stain soaks in, ragged at its lower
   end. k doubling steps carry the strongest source above down to every texel. The runs then wander sideways, each a little its own way.
3. blend: grime = big torn patches (noise whose coordinates are pushed by finer noise) + hollows (``settle``) + the
   unit's own taste for dirt (``id``) + runs + speckle. worn = edges and high spots + patches. Hollows and edges count in some parts of
   the wall and hardly in others, so there is no line of dirt or wear round every piece. drift = slow change.
4. cuts: grime and worn are cut at quantiles, so ``amount`` is the share covered on any surface.
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.blur import blur_field
from patina.tex.reference.fractal import noise, smooth
from patina.tex.reference.histogram import levels_of

F32 = np.float32
U32 = np.uint32


RING = [(2, 0), (-2, 0), (0, 2), (0, -2), (2, 2), (-2, 2), (2, -2), (-2, -2), (4, 0), (-4, 0), (0, 4), (0, -4)]         # half steps


def run_cells(width_texels, w) -> int:
    """Columns of runs per tile."""
    return int(min(max(round(0.7 * w / max(float(width_texels), 1.0)), 4), 256))


def fall_steps(length_texels) -> list[int]:
    """Doubling steps until 2.5 run lengths are covered."""
    n = max(int(math.ceil(math.log2(max(2.5 * float(length_texels), 2.0)))), 1)
    return [1 << k for k in range(n)]


def cuts(share) -> tuple[float, float]:
    """The two quantiles between which a mask rises, so that about ``share`` of the surface is covered."""
    s = float(share)
    half = 0.35 * min(s, 1.0 - s)
    return 1.0 - s - half, 1.0 - s + half


def pit(b1, front, top, step):
    """0..1: how much a texel lies at the back of a deep opening: far behind the wall's front (``front``, the middle height), here and
    a little further down."""
    return smooth(0.20, 0.50, (front - np.minimum(np.roll(b1, -4 * step, 0), np.roll(b1, -2 * step, 0))) / top)


def geo(h, scale):
    b1, b2 = blur_field(h, 0.35 * scale), blur_field(h, 1.6 * scale)
    step = max(int(math.floor(0.6 * scale + 0.5)), 1)
    # a ledge: the ground stays back below it. A joint does not count: the next brick comes as far forward as the one above
    over = np.roll(b1, step, 0) - np.maximum(b1, np.maximum(np.roll(b1, -2 * step, 0), np.roll(b1, -4 * step, 0)))
    return tuple(x.astype(F32) for x in (b1 - h, b2 - b1, np.maximum(over, 0), np.abs(h - b2), b1)) + (step,)


def field(s, U, V, W, over, deep, q, f_run, length):
    """(streak, its fade per texel, stain, its fade) at the start of every run."""
    # a ledge stands out against the small relief round it. Rain that drips off the head of a deep opening does not reach its back
    ledge = smooth(0.33, 0.68, over / (over + q)) * (F32(1) - deep)
    start = smooth(-0.22, 0.25, noise(rng.hash_seed(s, 1), U, V, max(f_run // 6, 2), W, 4, 0.8))
    col = noise(rng.hash_seed(s, 2), U, np.zeros_like(U), max(f_run // 4, 2), W, 4, 0.95)
    c = np.clip(F32(0.5) + F32(1.1) * col, 0, 1).astype(F32)
    wide = noise(rng.hash_seed(s, 12), U, np.zeros_like(U), max(f_run // 16, 3), W, 5, 0.6)
    damp = np.clip(F32(0.33) + F32(2.6) * wide, F32(0.02), 1).astype(F32)
    ln, soak = F32(0.15) + F32(1.7) * c * c, F32(0.08) + F32(0.55) * damp
    return ((ledge * start).astype(F32), (F32(1) / np.maximum(F32(length) * F32(0.8) * ln, F32(0.5))).astype(F32),
            (ledge * damp).astype(F32), (F32(1) / np.maximum(F32(length) * F32(0.8) * soak, F32(0.5))).astype(F32))


def fall(run, fade, steps):
    for k in steps:
        run = np.maximum(run, np.roll(run, k, 0) * np.exp(-fade * F32(k))).astype(F32)
    return run


def weather(ctx, inputs, p):
    w, h = ctx.size
    W, H = F32(w), F32(h)
    half = F32(0.5)
    s = rng.hash_seed(ctx.seed, p["seed"])
    U, V = np.meshgrid(((np.arange(w, dtype=F32) + half) / W).astype(F32), ((np.arange(h, dtype=F32) + half) / H).astype(F32))
    height = np.asarray(inputs["height"], F32)
    small, broad, over, away, b1, step = geo(height, p["scale"])
    q, top = levels_of(away, 0.7, 0.98)[:2]
    q = max(q, F32(1e-6))
    deep = pit(b1, levels_of(height, 0.5, 0.5)[0], max(top, F32(1e-6)), step)
    f_run = run_cells(p["run_width"], w)
    run, fade, stain, soak = field(s, U, V, W, over, deep, q, f_run, p["run_length"])
    if p["gravity"] == "down":
        run, stain = (fall(a, b, fall_steps(p["run_length"])) for a, b in ((run, fade), (stain, soak)))
    hollow, low = (small / (np.abs(small) + q)).astype(F32), (broad / (np.abs(broad) + q)).astype(F32)
    ident = inputs.get("id")
    own = half
    if ident is not None:
        # a unit's own share of the dirt ends before its border: the joint between two units is one piece of mortar
        ident = np.asarray(ident, U32)
        same = sum((np.roll(ident, (-(y * step // 2), -(x * step // 2)), (0, 1)) == ident).astype(F32) / F32(12) for x, y in RING)
        own = half + (rng.u01(rng.hash2(rng.hash_seed(s, 9), ident, U32(0))) - half) * smooth(0.55, 1.0, same.astype(F32))
    pu, pv = noise(rng.hash_seed(s, 3), U, V, 6, W, 5, 0.62), noise(rng.hash_seed(s, 4), U, V, 6, W, 5, 0.62)
    patch = noise(rng.hash_seed(s, 5), (U + F32(0.10) * pu).astype(F32), (V + F32(0.10) * pv).astype(F32), 2, W, 9, 0.66)
    speck = noise(rng.hash_seed(s, 6), U, V, 48, W, 4, 0.8)
    stretch = noise(rng.hash_seed(s, 7), U, V, (24, 3), W, 5, 0.7)
    # the runs wander a little and thin out in stretches
    sway = F32(5.0 * p["run_width"]) * noise(rng.hash_seed(s, 8), U, V, (max(f_run // 6, 3), 9), W, 5, 0.6)
    sx = (np.arange(w, dtype=F32)[None, :] + sway).astype(F32)
    x0 = np.floor(sx).astype(np.int64)
    fx = (sx - np.floor(sx)).astype(F32)
    rows = np.arange(h)[:, None]

    def moved(a):
        left, right = a[rows, np.mod(x0, w)], a[rows, np.mod(x0 + 1, w)]
        return (left + (right - left) * fx).astype(F32)

    streak = moved(run) * np.clip(F32(0.75) + F32(0.9) * stretch + half * speck, 0, 1)
    wash = moved(stain) * np.clip(F32(0.50) + F32(1.1) * stretch + F32(0.7) * speck, 0, 1)
    runs = np.clip((streak + F32(0.7) * wash * (F32(1) - streak)) * (F32(1) - F32(0.85) * deep), 0, 1).astype(F32)
    # no joint is dirty all along and no edge rubbed all along: both come in patches of their own
    here, there = (smooth(-0.14, 0.18, noise(rng.hash_seed(s, k), U, V, f, W, 5, 0.6)) for k, f in ((13, 4), (14, 5)))
    dirt = (F32(1.3) * patch + F32(p["settle"]) * (F32(0.55) * hollow + F32(0.35) * low) * (F32(0.15) + F32(0.85) * here) + F32(0.30) * (own - half) + F32(0.25) * runs
            + F32(0.22) * speck + F32(0.10) * stretch).astype(F32)
    rub = (-(F32(0.75) * hollow + F32(0.5) * low) * (F32(0.10) + F32(0.90) * there) + F32(1.5) * noise(rng.hash_seed(s, 10), U, V, 6, W, 7, 0.7)
           + F32(0.25) * speck + F32(0.35) * there).astype(F32)
    drift = np.clip(half + noise(rng.hash_seed(s, 11), (U + F32(0.06) * pu).astype(F32), (V + F32(0.06) * pv).astype(F32), 2, W, 6, 0.55)
                    + F32(0.12) * stretch, 0, 1).astype(F32)

    def cover(x, share):
        lo, hi = levels_of(x, *cuts(share))[:2]
        if share <= 0:
            return np.zeros_like(x)
        t = np.clip((x - lo) / (max(hi, lo + F32(1e-4)) - lo), 0, 1).astype(F32)
        return (t * t * (F32(3) - F32(2) * t)).astype(F32)

    return {"grime": cover(dirt, p["amount"]), "runs": runs, "worn": cover(rub, 0.3 * p["wear"]), "drift": drift}
