"""numpy references for the point-wise tone nodes: invert, remap, threshold, smoothstep, posterize,
curve. Each is Gray or Color (each channel the same way, internals 2.5), mirroring the WGSL in
patina/tex/wgsl/tone/ operation by operation in float32. ``curve_table`` is the host maths the curve
node shares with its shader (monotone cubic slopes)."""

from __future__ import annotations

import numpy as np

from patina.tex.reference.poly import fetch, store, type_of

F32 = np.float32


def _per_channel(ctx, inputs, f1):
    t = type_of(ctx, "x", inputs["x"])
    v = fetch(inputs["x"], t)
    out = np.empty_like(v)
    with np.errstate(all="ignore"):
        for c in range(3):
            out[..., c] = f1(v[..., c])
    out[..., 3] = 1.0
    return {"out": store(out, t)}


def invert(ctx, inputs, params):
    return _per_channel(ctx, inputs, lambda v: F32(1.0) - v)


def _remap_d(params) -> F32:
    d = F32(F32(params["from_hi"]) - F32(params["from_lo"]))
    if abs(d) < F32(1e-6):
        d = F32(-1e-6) if d < 0 else F32(1e-6)
    return d


def remap(ctx, inputs, params):
    flo, tlo, thi = F32(params["from_lo"]), F32(params["to_lo"]), F32(params["to_hi"])
    d = _remap_d(params)

    def f1(v):
        t = ((v - flo) / d).astype(F32)
        if params["clamp"]:
            t = np.clip(t, F32(0), F32(1))
        return (tlo + (thi - tlo) * t).astype(F32)

    return _per_channel(ctx, inputs, f1)


def remap_range(params):
    lo, hi = params["to_lo"], params["to_hi"]
    if params["clamp"]:
        return {"out": (min(lo, hi), max(lo, hi))}
    d = float(_remap_d(params))
    ends = [lo + (hi - lo) * ((x - params["from_lo"]) / d) for x in (0.0, 1.0)]
    return {"out": (min(ends), max(ends))}


def threshold(ctx, inputs, params):
    lv = F32(params["level"])
    return _per_channel(ctx, inputs, lambda v: np.where(v >= lv, F32(1), F32(0)).astype(F32))


def smoothstep(ctx, inputs, params):
    lo, hi = F32(params["lo"]), F32(params["hi"])
    d = F32(hi - lo)
    d = min(d, F32(-1e-6)) if d < 0 else max(d, F32(1e-6))      # hi below lo: it falls

    def f1(v):
        t = np.clip((v - lo) / d, F32(0), F32(1)).astype(F32)
        return (t * t * (F32(3) - F32(2) * t)).astype(F32)

    return _per_channel(ctx, inputs, f1)


def posterize(ctx, inputs, params):
    n = F32(params["steps"])
    return _per_channel(ctx, inputs,
                        lambda v: (np.clip(np.floor(v * n), F32(0), n - F32(1)) / (n - F32(1))).astype(F32))


def curve_table(points) -> np.ndarray:
    """(n, 4) float32 rows (x, y, slope, 0) with PCHIP slopes (Fritsch-Carlson): the cubic is
    monotone wherever the points are, so it never overshoots them."""
    p = np.asarray(points, dtype=np.float64)
    x, y = p[:, 0], p[:, 1]
    h = np.diff(x)
    d = np.diff(y) / h
    m = np.zeros(len(x))
    if len(x) == 2:
        m[:] = d[0]
    else:
        for k in range(1, len(x) - 1):
            if d[k - 1] * d[k] > 0:
                w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
                m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
        # end slopes: the one-sided secant, which keeps the Fritsch-Carlson bound with the
        # harmonic interior slopes (alpha = 1, beta <= 3)
        m[0], m[-1] = d[0], d[-1]
        if d[0] * d[1] <= 0:
            m[0] = d[0] if abs(d[0]) > 0 else 0.0
    out = np.zeros((len(x), 4), dtype=np.float32)
    out[:, 0], out[:, 1], out[:, 2] = x, y, m
    return out


def curve_eval(v: np.ndarray, tab: np.ndarray) -> np.ndarray:
    v = v.astype(F32)
    n = len(tab)
    i = np.zeros(v.shape, dtype=np.int64)
    for k in range(1, n - 1):
        i = np.where(v >= tab[k, 0], k, i)
    a, b = tab[i], tab[i + 1]
    h = (b[..., 0] - a[..., 0]).astype(F32)
    t = ((v - a[..., 0]) / h).astype(F32)
    t2 = t * t
    t3 = t2 * t
    h00 = F32(2) * t3 - F32(3) * t2 + F32(1)
    h10 = t3 - F32(2) * t2 + t
    h01 = F32(-2) * t3 + F32(3) * t2
    h11 = t3 - t2
    y = h00 * a[..., 1] + h10 * h * a[..., 2] + h01 * b[..., 1] + h11 * h * b[..., 2]
    y = np.where(v <= tab[0, 0], tab[0, 1], y)
    y = np.where(v >= tab[-1, 0], tab[-1, 1], y)
    return y.astype(F32)


def curve(ctx, inputs, params):
    tab = curve_table(params["points"])
    return _per_channel(ctx, inputs, lambda v: curve_eval(v, tab))


def curve_range(params):
    ys = [y for _, y in params["points"]]
    return {"out": (min(ys), max(ys))}
