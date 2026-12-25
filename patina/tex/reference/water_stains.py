"""numpy reference for water_stains (patina/tex/wgsl/filter/water_stains.wgsl, water_fall.wgsl, lib/water.wgsl): rain and grime that ran down a wall.

1. How far the water comes. Every column of the wall has a reach of its own around ``length``, a few heavy runs go far (``uneven``). Without a
   source it starts at the top edge. With one it falls from every source texel: steps of 1, 2, 4 ... texels, each keeps the stronger of what is
   here and what comes from above, less the way it fell. A narrow source gives less water, so its run tapers. ``wet`` = 1 at the source, 0 at the end.
2. How much of the wall is stained there: strength * wet, or the measured ``amount`` (smoothed along the run, each column reads it at a height
   of its own, so a coarse table leaves no blocks).
3. Streaks of four widths, clouds, grain down to the texel and the ``surface`` are added up and cut by two soft thresholds: a film, and what
   grows in it, which comes in specks. Where little is left the run therefore breaks up into grain instead of fading. The thresholds
   are set so that the mean is the amount asked for: the sum is close to a normal distribution, so probit(amount) times its spread.
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.detail import pink
from patina.tex.reference.fractal import noise, smooth
from patina.tex.reference.spatial import roll_get, sample_off

F32, U32 = np.float32, np.uint32


def plan_numbers(p, size) -> dict:
    """f, ly, g: cells per tile of the broadest runs, of their changes on the way down and of the largest specks; spread: how much the soft
    thresholds of film and growth and the noise under them spread, so that the mean comes out as asked for."""
    w, h = size
    f = min(max(int(w / max(p["width"], 1e-6) + 0.5), 3), 400)
    ly = min(max(int(0.8 * h / max(p["length"], 1e-6) + 0.5), 1), 64)
    g = min(max(int(w / max(p["speck"], 1e-6) + 0.5), 4), 1024)
    runs, gr = (2.0 * p["streaky"]) ** 2 * (0.6 + 0.4 * p["uneven"] ** 2), (2.0 * p["grain"]) ** 2
    return {"f": f, "ly": ly, "g": g, "spread": (math.sqrt(4.4 + runs + 0.18 + 0.23 * gr), math.sqrt(2.0 + runs + 0.18 + 1.3 * gr))}


def column(s, x, f, uneven, W):
    """(how much farther than the others water runs at x, 0..1 = a heavy run)."""
    y = np.full(x.shape, F32(0.37))
    a, b, c = (F32(4.7) * noise(rng.hash_seed(s, U32(k)), x, y, (f * m, 1), W, 1, 1.0) for k, m in ((1, 1), (2, 4), (3, 2)))
    heavy = smooth(0.9, 2.0, c)
    return (np.exp(uneven * (F32(0.55) * a + F32(0.35) * b)) * (F32(1) + F32(0.6) * uneven * heavy)).astype(F32), heavy


def probit(p):
    return (F32(4.91) * (np.power(p, F32(0.14)) - np.power(F32(1) - p, F32(0.14)))).astype(F32)


def fall(s, source, f, p, W):
    h, w = source.shape
    full = np.zeros(source.shape, F32)
    zero = np.zeros(source.shape, F32)
    for i in range(-4, 5):
        full = full + np.clip(sample_off(source, zero, zero + F32(i) * p["width"] / F32(24)), 0, 1).astype(F32) / F32(9)
    out = np.where(source > F32(0.02), np.minimum(source, F32(1)) * (F32(0.25) + F32(0.75) * full), F32(-8)).astype(F32)
    reach = p["length"] * column(s, ((np.arange(w)[None, :] + F32(0.5)) / F32(w)).astype(F32), f, p["uneven"], W)[0]
    step = 1
    while step < h:
        out = np.maximum(out, roll_get(out, -step, 0) - F32(step) / reach).astype(F32)
        step *= 2
    return out


def water_stains(ctx, inputs, params):
    w, h = ctx.size
    W, one, half = F32(w), F32(1), F32(0.5)
    p = {k: F32(v) for k, v in params.items() if k != "seed"}
    plan = plan_numbers(params, ctx.size)
    f, ly, g, spread = plan["f"], plan["ly"], plan["g"], [F32(v) for v in plan["spread"]]
    s = rng.hash_seed(ctx.seed, params["seed"])
    Y, X = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    U, V = ((X + 0.5) / w).astype(F32), ((Y + 0.5) / h).astype(F32)
    gr, uneven = F32(2) * p["grain"], p["uneven"]

    def fr(k, cells, o, gain):
        return noise(rng.hash_seed(s, U32(k)), U, V, cells, W, o, gain)

    def streak(k, u, v, nx, ny):
        return F32(4.7) * noise(rng.hash_seed(s, U32(k)), u, v, (nx, ny), W, 1, 1.0)

    mid, fine = F32(8.7) * fr(11, max(g // 7, 2), 5, 0.6), F32(9) * fr(12, g, 4, 0.75)
    pix = F32(2.7) * pink(rng.hash_seed(s, U32(13)), U, V, g * 5, W)
    spots, flecks = F32(9) * fr(14, max(g // 2, 2), 4, 0.6), F32(7.2) * fr(15, g * 2, 3, 0.5)
    cloud = F32(7.2) * fr(16, max(f // 3, 2), 3, 0.5)

    side = (p["wander"] * F32(0.13) * p["width"] * streak(21, U, V, max(f // 2, 2), ly * 3) + F32(0.03) * gr * p["speck"] * fine).astype(F32)
    x = (U + side / W).astype(F32)
    reach, heavy = column(s, x, f, uneven, W)
    wet = one - (Y.astype(F32) + half) / (p["length"] * reach)
    zero = np.zeros(U.shape, F32)
    if inputs.get("source") is not None:
        wet = sample_off(fall(s, inputs["source"].astype(F32), f, p, W), zero, side)
    jag = (uneven * (F32(0.14) * streak(22, U, V, f * 4, ly) + F32(0.07) * streak(23, U, V, f * 13, ly * 2)) + F32(0.02) * gr * mid).astype(F32)
    wet = np.clip(wet + jag * np.clip(one - wet, 0, 1), 0, 1).astype(F32)
    want = p["strength"] * wet
    if inputs.get("amount") is not None:
        want = np.zeros(U.shape, F32)
        for i in range(-3, 4):
            want = want + sample_off(inputs["amount"].astype(F32), p["length"] * (F32(0.4) * jag + F32(0.045) * F32(i)), side) * F32(4 - abs(i)) / F32(16)
    want = np.clip(want, 0, 1).astype(F32)

    st = (F32(0.40) * streak(31, x, V, f * 20, ly * 2) + F32(0.45) * streak(32, x, V, f * 7, ly) + F32(0.38) * streak(33, x, V, f * 5 // 2, ly) + F32(0.30) * streak(34, x, V, f, ly))
    runs = p["streaky"] * F32(2) * (st + F32(2.2) * uneven * heavy)
    dirt = F32(4) * (half - inputs["surface"].astype(F32)) if inputs.get("surface") is not None else F32(0)
    q = probit(want)
    a = runs + F32(0.42) * cloud + gr * (F32(0.40) * mid + F32(0.20) * fine + F32(0.16) * pix) + half * dirt
    b = runs + F32(0.42) * cloud + gr * (F32(0.42) * mid + F32(0.62) * fine + F32(0.50) * pix + F32(0.55) * spots
                                         - F32(1.5) * smooth(1.2, 2.4, spots) + F32(1.6) * smooth(1.3, 2.4, flecks)) + dirt
    film, growth = smooth(-4.5, 4.9, a + F32(0.2) + spread[0] * q), smooth(-3.0, 3.3, b + F32(0.15) + spread[1] * q)
    return {"out": (film + (growth - film) * F32(0.4)).astype(F32), "growth": growth, "wet": wet}
