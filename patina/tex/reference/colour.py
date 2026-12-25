"""numpy references for the colour nodes: mix, blend, ramp, hsv, grayscale, split, combine.
Each mirrors its WGSL in patina/tex/wgsl/colour/ in float32; mix and blend are polymorphic
(internals 2.5) and compute on four channels like the shader."""

from __future__ import annotations

import numpy as np

from patina.tex.reference.poly import fetch, store, type_of, widest

F32 = np.float32
BLEND_MODES = ("normal", "add", "subtract", "multiply", "screen", "overlay", "soft_light", "min", "max",
               "difference")


def _out_type(ctx, names, inputs):
    t = ctx.type_of("out") if hasattr(ctx, "type_of") else None
    return t or widest([type_of(ctx, n, inputs[n]) for n in names])


def mix(ctx, inputs, params):
    a = fetch(inputs["a"], type_of(ctx, "a", inputs["a"]))
    b = fetch(inputs["b"], type_of(ctx, "b", inputs["b"]))
    t = fetch(inputs["t"], "Gray")[..., :1]
    return {"out": store((a * (F32(1) - t) + b * t).astype(F32), _out_type(ctx, ("a", "b"), inputs))}


def _soft_d(a):
    with np.errstate(invalid="ignore"):
        return np.where(a <= F32(0.25), ((F32(16) * a - F32(12)) * a + F32(4)) * a,
                        np.sqrt(np.maximum(a, F32(0)))).astype(F32)


def blend1(mode: str, a, b):
    one, two = F32(1), F32(2)
    if mode == "normal":
        return b
    if mode == "add":
        return a + b
    if mode == "subtract":
        return a - b
    if mode == "multiply":
        return a * b
    if mode == "screen":
        return one - (one - a) * (one - b)
    if mode == "overlay":
        return np.where(a <= F32(0.5), two * a * b, one - two * (one - a) * (one - b))
    if mode == "soft_light":
        return np.where(b <= F32(0.5), a - (one - two * b) * a * (one - a), a + (two * b - one) * (_soft_d(a) - a))
    if mode == "min":
        return np.minimum(a, b)
    if mode == "max":
        return np.maximum(a, b)
    return np.abs(a - b)


def blend(ctx, inputs, params):
    a = fetch(inputs["base"], type_of(ctx, "base", inputs["base"]))
    b = fetch(inputs["top"], type_of(ctx, "top", inputs["top"]))
    k = np.full(a.shape[:2] + (1,), F32(params["opacity"]), dtype=F32)
    if "mask" in inputs:
        k = (k * fetch(inputs["mask"], "Gray")[..., :1]).astype(F32)
    f = np.ones_like(a)
    for c in range(3):
        f[..., c] = blend1(params["mode"], a[..., c], b[..., c])
    return {"out": store((a * (F32(1) - k) + f * k).astype(F32), _out_type(ctx, ("base", "top"), inputs))}


def blend_range(params):
    return {"out": {"add": (0.0, 2.0), "subtract": (-1.0, 1.0)}.get(params["mode"], (0.0, 1.0))}


def ramp_table(stops) -> np.ndarray:
    return np.asarray(stops, dtype=F32).reshape(-1, 4)


def ramp(ctx, inputs, params):
    tab = ramp_table(params["stops"])
    v = inputs["x"].astype(F32)
    n = len(tab)
    i = np.zeros(v.shape, dtype=np.int64)
    for k in range(1, n):
        i = np.where(v >= tab[k, 0], k, i)
    i = np.minimum(i, n - 2) if n > 1 else i
    s0 = tab[i]
    s1 = tab[np.minimum(i + 1, n - 1)]
    t = np.clip((v - s0[..., 0]) / np.maximum(s1[..., 0] - s0[..., 0], F32(1e-6)), F32(0), F32(1)).astype(F32)
    mode = params["interpolation"]
    if mode == "smooth":
        t = (t * t * (F32(3) - F32(2) * t)).astype(F32)
    elif mode == "constant":
        t = np.zeros_like(t)
    c = s0[..., 1:] * (F32(1) - t[..., None]) + s1[..., 1:] * t[..., None]
    c = np.where((v >= tab[-1, 0])[..., None], tab[-1, 1:], c)
    c = np.where((v <= tab[0, 0])[..., None], tab[0, 1:], c)
    out = np.ones(v.shape + (4,), dtype=F32)
    out[..., :3] = c
    return {"out": out}


def ramp_range(params):
    cols = [c for s in params["stops"] for c in s[1:]]
    return {"out": (min(cols), max(cols))}


def linear_to_srgb(c):
    c = c.astype(F32)
    with np.errstate(invalid="ignore"):
        hi = F32(1.055) * np.power(np.maximum(c, F32(0)), F32(1.0 / 2.4)) - F32(0.055)
    return np.where(c <= F32(0.0031308), c * F32(12.92), hi).astype(F32)


def srgb_to_linear(c):
    c = c.astype(F32)
    hi = np.power((np.maximum(c, F32(0)) + F32(0.055)) / F32(1.055), F32(2.4))
    return np.where(c <= F32(0.04045), c / F32(12.92), hi).astype(F32)


def rgb_to_hsv(c):
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    mx = np.maximum(r, np.maximum(g, b))
    mn = np.minimum(r, np.minimum(g, b))
    d = mx - mn
    with np.errstate(all="ignore"):
        h = np.where(mx == r, (g - b) / d, np.where(mx == g, (b - r) / d + F32(2), (r - g) / d + F32(4)))
        h = (h / F32(6)).astype(F32)
        h = h - np.floor(h)
        h = np.where(d > 0, h, F32(0))
        s = np.where(mx > 0, d / mx, F32(0))
    return np.stack([h, s, mx], axis=-1).astype(F32)


def hsv_to_rgb(c):
    k = np.array([1.0, 2.0 / 3.0, 1.0 / 3.0], dtype=F32)
    q = c[..., :1] + k
    f = np.abs((q - np.floor(q)) * F32(6) - F32(3)) - F32(1)
    w = np.clip(f, F32(0), F32(1))
    return (c[..., 2:3] * (F32(1) * (F32(1) - c[..., 1:2]) + w * c[..., 1:2])).astype(F32)


def hsv(ctx, inputs, params):
    lin = inputs["x"][..., :3].astype(F32)
    h = rgb_to_hsv(linear_to_srgb(lin))
    hh = (h[..., 0] + F32(params["hue"])).astype(F32)
    h = np.stack([hh - np.floor(hh), np.clip(h[..., 1] * F32(params["saturation"]), F32(0), F32(1)),
                  h[..., 2] * F32(params["value"])], axis=-1).astype(F32)
    out = np.ones(lin.shape[:2] + (4,), dtype=F32)
    out[..., :3] = srgb_to_linear(hsv_to_rgb(h))
    return {"out": out}


def hsv_range(params):
    return {"out": (0.0, 1.0)} if params["value"] <= 1.0 else {"out": None}


def grayscale(ctx, inputs, params):
    c = inputs["x"].astype(F32)
    return {"out": (c[..., 0] * F32(0.2126) + c[..., 1] * F32(0.7152) + c[..., 2] * F32(0.0722)).astype(F32)}


def split(ctx, inputs, params):
    c = inputs["x"].astype(F32)
    return {"r": c[..., 0].copy(), "g": c[..., 1].copy(), "b": c[..., 2].copy()}


def combine(ctx, inputs, params):
    r = inputs["r"].astype(F32)
    out = np.ones(r.shape + (4,), dtype=F32)
    out[..., 0], out[..., 1], out[..., 2] = r, inputs["g"], inputs["b"]
    return {"out": out}
