"""numpy reference for smear: a one-sided smear along a fixed direction.

Mirror of patina/tex/wgsl/filter/smear.wgsl: each texel combines n + 1 bilinear reads at
p - d * (k * L / n), k = 0..n, d = (cos angle, sin angle), L = length (texels) times
length_by at the texel (length_at="tail"), n = clamp(ceil(length), 1, 256); weight (1 - k / n)^falloff.
length_at="mark" (the default with length_by bound): sample k at t = k * length / n reads length_by
there too, Lm = length * length_by, weight (1 - t / Lm)^falloff for t < Lm, else 0.
max mode: max of x * w; average: sum(x * w) / sum(w).
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference.poly import fetch, store, type_of
from patina.tex.reference.spatial import F32, sample_off


def steps(length_texels: float) -> int:
    return int(min(max(math.ceil(np.float32(length_texels)), 1), 256))


def _weight(s, falloff):
    if falloff == 0.0:
        return F32(1.0)
    b = F32(1.0) - s
    if b <= 0:
        return F32(0.0)
    return F32(np.power(b, F32(falloff)))


def _smear_at_mark(x, lb, params):
    """length_at="mark": the length is read at each sample (the mark), weight (1 - t / Lm)^falloff."""
    n = steps(params["length"])
    a = F32(F32(params["angle"]) * F32(0.017453292))
    dx, dy = F32(np.cos(a)), F32(np.sin(a))
    st = F32(F32(params["length"]) / F32(n))
    lb = np.asarray(lb, dtype=F32)
    acc = x.copy()
    wsum = np.ones(x.shape[:2], dtype=F32)
    falloff = float(params["falloff"])
    for k in range(1, n + 1):
        t = F32(F32(k) * st)
        off = F32(-t)
        lm = (F32(params["length"]) * np.clip(sample_off(lb, dy * off, dx * off), F32(0.0), F32(1.0))).astype(F32)
        inside = t < lm
        s = np.where(inside, t / np.where(inside, lm, F32(1.0)), F32(0.0)).astype(F32)
        if falloff == 0.0:
            wt = inside.astype(F32)
        else:
            wt = np.where(inside, np.power(np.maximum(F32(1.0) - s, F32(0.0)), F32(falloff)), F32(0.0)).astype(F32)
        v = sample_off(x, (dy * off).astype(F32), (dx * off).astype(F32))
        wv = wt if v.ndim == 2 else wt[..., None]
        if params["mode"] == "max":
            acc = np.maximum(acc, (v * wv).astype(F32))
        else:
            acc = (acc + v * wv).astype(F32)
            wsum = (wsum + wt).astype(F32)
    if params["mode"] == "average":
        acc = (acc / (wsum if acc.ndim == 2 else wsum[..., None])).astype(F32)
    return acc


def smear(ctx, inputs, params):
    tx = type_of(ctx, "x", inputs["x"])
    x = fetch(inputs["x"], tx)
    if "length_by" in inputs and params.get("length_at", "mark") == "mark":
        return {"out": store(_smear_at_mark(x, inputs["length_by"], params), tx)}
    h, w = x.shape[:2]
    L = np.full((h, w), F32(params["length"]), dtype=F32)
    if "length_by" in inputs:
        L = (L * np.clip(np.asarray(inputs["length_by"], dtype=F32), F32(0.0), F32(1.0))).astype(F32)
    n = steps(params["length"])
    a = F32(F32(params["angle"]) * F32(0.017453292))
    dx, dy = F32(np.cos(a)), F32(np.sin(a))
    stp = (L / F32(n)).astype(F32)
    acc = x.copy()
    wsum = F32(1.0)
    mode = params["mode"]
    for k in range(1, n + 1):
        s = F32(F32(k) / F32(n))
        wt = _weight(s, float(params["falloff"]))
        off = (-(F32(k) * stp)).astype(F32)
        v = sample_off(x, (dy * off).astype(F32), (dx * off).astype(F32))
        if mode == "max":
            acc = np.maximum(acc, (v * wt).astype(F32))
        else:
            acc = (acc + v * wt).astype(F32)
            wsum = F32(wsum + wt)
    if mode == "average":
        acc = (acc / wsum).astype(F32)
    return {"out": store(acc, tx)}
