"""numpy references for auto_levels and histogram_scan, mirroring the shared histogram passes
(patina/tex/nodes/_histogram.py, patina/tex/wgsl/tone/hist_*.wgsl) in float32: min/max over the
data channels, a 256-bin histogram over [min, max], quantiles interpolated inside their bin."""

from __future__ import annotations

import numpy as np

from patina.tex.reference.poly import CHANNELS, fetch, store, type_of

F32 = np.float32
BINS = 256


def _data(x: np.ndarray, t: str) -> np.ndarray:
    return fetch(x, t)[..., : CHANNELS[t]]


def histogram(vals: np.ndarray) -> tuple[np.ndarray, F32, F32]:
    lo, hi = F32(vals.min()), F32(vals.max())
    spread = F32(hi - lo)
    scale = F32(BINS) / spread if spread > 0 else F32(0)
    b = np.minimum(np.floor((vals - lo) * scale).astype(np.int64), BINS - 1)
    return np.bincount(b.ravel(), minlength=BINS), lo, hi


def quantile(counts, q, total, lo, w) -> F32:
    goal = F32(F32(q) * total)
    cum = F32(0)
    last = 0
    for b in range(BINS):
        c = F32(counts[b])
        if c > 0:
            if F32(cum + c) >= goal:
                frac = min(max(F32((goal - cum) / c), F32(0)), F32(1))
                return F32(lo + F32(F32(b) + frac) * w)
            last = b
        cum = F32(cum + c)
    return F32(lo + F32(last + 1) * w)


def levels_of(vals, p_lo, p_hi):
    counts, lo, hi = histogram(vals)
    total = F32(0)
    for c in counts:
        total = F32(total + F32(c))
    w = F32(F32(hi - lo) / F32(BINS))
    return quantile(counts, p_lo, total, lo, w), quantile(counts, p_hi, total, lo, w), lo, hi


def auto_levels(ctx, inputs, params):
    t = type_of(ctx, "x", inputs["x"])
    v = fetch(inputs["x"], t)
    a, b, _, _ = levels_of(_data(inputs["x"], t), params["low"], params["high"])
    d = max(F32(b - a), F32(1e-6))
    return {"out": store(np.clip((v - a) / d, F32(0), F32(1)).astype(F32), t)}


def histogram_scan(ctx, inputs, params):
    x = inputs["x"].astype(F32)
    q = F32(1) - F32(params["position"])
    t, _, lo, hi = levels_of(x, q, q)
    width = F32(F32(F32(1) - F32(params["contrast"])) * F32(hi - lo))
    if width >= F32(1e-6):
        out = np.clip((x - t) / width + F32(0.5), F32(0), F32(1))
    else:
        out = np.where(x >= t, F32(1), F32(0))
    return {"out": out.astype(F32)}
