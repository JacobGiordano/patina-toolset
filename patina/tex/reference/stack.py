"""numpy references of the internal layer-stack nodes (patina/tex/nodes/stack_internal.py).

The maths is in docs/internals.md, section 10.2
(opacity scales height_blend's coverage instead of shifting its mask; softness 0 is a hard step
that is 0.5 where the heights are equal). Each function mirrors its shader in
patina/tex/wgsl/stack/ step by step in float32.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference.poly import fetch, store, type_of

F32 = np.float32
MODES = ("add", "subtract", "height_max", "height_min", "height_blend", "replace", "keep")
# layer(blend_albedo=...): how a layer's colour combines with the stack under it
BLEND_MODES = ("normal", "multiply")
BLOCK = 16


def smooth(a, b, x):
    """smoothstep(a, b, x), the usual cubic, a < b."""
    a, b = F32(a), F32(b)
    t = np.clip((np.asarray(x, dtype=F32) - a) / (b - a), F32(0.0), F32(1.0)).astype(F32)
    return (t * t * (F32(3.0) - F32(2.0) * t)).astype(F32)


TIE_ULPS = F32(4.76837158e-7)   # 4 * 2^-23: the hard step's tie band, relative (internals 10.2)


def soft(s, x, mag=1.0):
    """smoothstep(-s, s, x); s <= 0: hard step, 0.5 inside the tie band |x| <= 4 ulp of
    max(mag, 1), 0 / 1 outside it. mag is the largest operand magnitude that went into x."""
    x = np.asarray(x, dtype=F32)
    if s <= 0:
        tie = (TIE_ULPS * np.maximum(np.asarray(mag, dtype=F32), F32(1.0))).astype(F32)
        return np.where(x > tie, F32(1.0), np.where(x < -tie, F32(0.0), F32(0.5))).astype(F32)
    return smooth(-F32(s), F32(s), x)


def height_mode(mode: str, H, m0, p, *, amount=1.0, level=0.0, scale=1.0, range=1.0,
                softness=0.0, opacity=1.0, guide=None, fillet=0.0):
    """(H', alpha, m) for one layer. H, m0 (mask, already clamped to [0, 1]) and p (profile) are
    float32 arrays or scalars. guide (follow > 0): the softened height below, which level then counts
    from. The public function for hand checks and the reference."""
    H = np.asarray(H, dtype=F32)
    m0 = np.asarray(m0, dtype=F32)
    p = np.asarray(p, dtype=F32)
    op = F32(opacity)
    m = (m0 * op).astype(F32)
    sp = (F32(scale) * p).astype(F32)
    hc = (F32(level) + sp).astype(F32)
    mag = np.maximum(np.maximum(np.abs(H), np.abs(F32(level))), np.abs(sp)).astype(F32)
    if guide is not None:
        guide = np.asarray(guide, dtype=F32)
        hc = (hc + guide).astype(F32)
        mag = np.maximum(mag, np.abs(guide)).astype(F32)
    a = m
    hn = H
    if mode == "add":
        hn = H + m * F32(amount) * p
    elif mode == "subtract":
        hn = H - m * F32(amount) * p
    elif mode == "height_max" and fillet > 0:
        # a smooth maximum: near the contact the layer banks up over what is there; it shows as far as it is thick
        k = F32(fillet)
        q = (np.maximum(k - np.abs(hc - H), F32(0.0)) / k).astype(F32)
        thick = (np.maximum(hc - H, F32(0.0)) + q * q * k * F32(0.25)).astype(F32)
        a = m * smooth(0.0, F32(softness) if softness > 0 else k * F32(0.125), thick)
        hn = H + m * thick
    elif mode == "height_max":
        a = m * soft(softness, hc - H, mag)
        hn = H + a * (hc - H)
    elif mode == "height_min":
        a = m * soft(softness, H - hc, mag)
        hn = H + a * (hc - H)
    elif mode == "height_blend":
        b = soft(softness, (hc - H) + (F32(2.0) * m0 - F32(1.0)) * F32(range),
                 np.maximum(mag, F32(range)))
        b = b * smooth(0.0, 0.02, m0)
        b = F32(1.0) - (F32(1.0) - b) * smooth(0.0, 0.02, F32(1.0) - m0)
        a = op * b
        hn = H + a * (hc - H)
    elif mode == "replace":
        hn = H + m * (hc - H)
    elif mode != "keep":
        raise ValueError(f"unknown height mode {mode!r}")
    shape = np.broadcast(H, m0, p).shape
    return (np.broadcast_to(np.asarray(hn, F32), shape).astype(F32),
            np.broadcast_to(np.asarray(a, F32), shape).astype(F32),
            np.broadcast_to(m, shape).astype(F32))


def stack_settle(ctx, inputs, params):
    """covers / ragged of the height modes: guide + noise + the level at which `share` of the image is covered."""
    from patina.tex.reference.histogram import levels_of

    h, own = inputs["below"].astype(F32), (F32(params["scale"]) * inputs["profile"]).astype(F32)
    d = (h - (own + inputs["guide"])).astype(F32)
    a, b, _, _ = levels_of(d, 0.16, 0.84)
    n = ((inputs["noise"] - F32(0.5)) * F32(4 * F32(params["ragged"])) * F32(b - a)).astype(F32)
    level = levels_of((d - n).astype(F32), params["share"], params["share"])[0] if params["find"] else F32(0)
    return {"out": (inputs["guide"] + n + level).astype(F32)}


def stack_height(ctx, inputs, params):
    H = np.asarray(inputs["below"], dtype=F32)
    m0 = np.clip(inputs["mask"], 0.0, 1.0).astype(F32) if "mask" in inputs else np.ones_like(H)
    p = np.asarray(inputs["profile"], dtype=F32) if "profile" in inputs else np.ones_like(H)
    hn, a, m = height_mode(params["mode"], H, m0, p, amount=params["amount"], level=params["level"],
                           scale=params["scale"], range=params["range"], softness=params["softness"],
                           opacity=params["opacity"], guide=inputs.get("guide"), fillet=params["fillet"])
    return {"height": hn, "alpha": a, "mask": m}


def stack_mix(ctx, inputs, params):
    tb = type_of(ctx, "below", inputs["below"])
    tt = type_of(ctx, "top", inputs["top"])
    b = fetch(inputs["below"], tb)
    t = fetch(inputs["top"], tt)
    a = (np.asarray(inputs["alpha"], dtype=F32) * F32(params["weight"]))[..., None]
    if params.get("mode", "normal") == "multiply":
        t = (b * t).astype(F32)
    out_t = ctx.type_of("out") if hasattr(ctx, "type_of") and ctx.type_of("out") else tb
    return {"out": store((b + a * (t - b)).astype(F32), out_t)}


def stack_occlude(ctx, inputs, params):
    a = np.asarray(inputs["a"], dtype=F32)
    b = np.clip(inputs["b"], 0.0, 1.0).astype(F32)
    return {"out": (a * (F32(1.0) - b)).astype(F32)}


def stack_decode_normal(ctx, inputs, params):
    v = np.asarray(inputs["enc"], dtype=F32)[..., :3] * F32(2.0) - F32(1.0)
    l2 = np.sum(v * v, axis=-1, keepdims=True)
    ok = l2 > F32(1e-12)
    n = np.where(ok, v / np.sqrt(np.where(ok, l2, F32(1.0))), np.array([0, 0, 1], F32))
    return {"out": np.concatenate([n, np.zeros(n.shape[:2] + (1,), F32)], axis=-1).astype(F32)}


def stack_hnorm(ctx, inputs, params):
    h = np.asarray(inputs["h"], dtype=F32)
    lo, hi = F32(h.min()), F32(h.max())
    d = hi - lo
    out = np.clip((h - lo) / d, 0.0, 1.0).astype(F32) if d > 0 else np.zeros_like(h)
    return {"out": out, "range": np.array([[[lo, hi]]], dtype=F32)}


def stack_hrange(ctx, inputs, params):
    h = np.asarray(inputs["h"], dtype=F32)
    lo, hi = F32(params["lo"]), F32(params["hi"])
    d = np.maximum(hi - lo, F32(1e-12))
    return {"out": np.clip((h - lo) / d, 0.0, 1.0).astype(F32)}


def stack_stats(ctx, inputs, params):
    """1 x 1 Color: (sum of mask, sum of alpha, sum of visible, count of texels with alpha above 0.5)."""
    s = [np.float64(np.asarray(inputs[n], dtype=F32).sum()) for n in ("mask", "alpha", "visible")]
    half = np.float64(np.count_nonzero(np.asarray(inputs["alpha"], dtype=F32) > 0.5))
    return {"stats": np.array([[[s[0], s[1], s[2], half]]], dtype=F32)}
