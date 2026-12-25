"""numpy reference for peel_off (patina/tex/wgsl/filter/peel_*.wgsl): a thin hard skin that comes off in torn flakes.

1. field: how loose the skin sits at each texel. Large patches where it started, broken into angular pieces of three sizes (``size``, a
   third and a ninth of it, ``stretch`` times as long along ``direction``; crooked cells, each looser on one side than on the other), crumbs down to the texel, corners and high spots of
   ``height`` first (``edges``), and with ``id`` every unit on its own: its own patches, its own luck, nothing runs over a joint.
   ``density`` says where: it moves the field up or down, so the borders stay torn, and near 0 the skin holds.
2. cut at a quantile: ``amount`` is the share that is gone, on any surface. The border is one texel wide however slowly the field rises:
   the field's own slope is divided out.
3. profile: the skin stands at 0.75 and curls up to 1 at its edge (``curl``); the body lies at 0 to 0.3, uneven, deeper in some pieces.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.blur import blur_field
from patina.tex.reference.detail import piece
from patina.tex.reference.fractal import noise, smooth
from patina.tex.reference.histogram import levels_of

F32 = np.float32
U32 = np.uint32


def cells(p, size) -> tuple[int, int]:
    """Pieces per tile, across and down: ``size`` wide, ``stretch`` times as long the way they run."""
    def fit(texels, w):
        return int(min(max(round(w / max(texels, 1.0)), 2), 512))

    long = max(float(p["size"]), 1.0) * float(p["stretch"])
    a, b = (long, p["size"]) if p["direction"] == "x" else (p["size"], long)
    return fit(float(a), size[0]), fit(float(b), size[1])


def times(n, k):
    return n[0] * k, n[1] * k


def exposed(h, size):
    """-1..1: hollows below 0, edges and high spots above, whatever the height's unit."""
    away = (h - blur_field(h, 0.5 * size)).astype(F32)
    q = max(levels_of(np.abs(away), 0.7, 0.98)[0], F32(1e-6))
    return (away / (np.abs(away) + q)).astype(F32)


def peel_off(ctx, inputs, p):
    w, h = ctx.size
    W, half, one = F32(w), F32(0.5), F32(1)
    U, V = np.meshgrid(((np.arange(w, dtype=F32) + half) / W).astype(F32), ((np.arange(h, dtype=F32) + half) / F32(h)).astype(F32))
    s = rng.hash_seed(ctx.seed, p["seed"])
    key, luck = s, F32(0)
    if inputs.get("id") is not None:
        key = rng.hash_seed(rng.hash_seed(s, 9), np.asarray(inputs["id"], U32))
        luck = (rng.u01(rng.hash2(key, U32(1), U32(77))) - half).astype(F32)
    n, rough = cells(p, ctx.size), F32(p["rough"])
    v1, h1 = piece(rng.hash_seed(key, 11), U, V, n, W)
    v2, _ = piece(rng.hash_seed(key, 12), U, V, times(n, 3), W)
    v3, _ = piece(rng.hash_seed(key, 13), U, V, times(n, 9), W)
    f = (F32(1.5) * noise(rng.hash_seed(key, 14), U, V, (max(n[0] // 3, 1), max(n[1] // 3, 1)), W, 4, 0.5) + F32(0.55) * luck
         + (F32(0.15) + F32(0.35) * rough) * (v1 - half) + (F32(0.05) + F32(0.25) * rough) * (v2 - half) + F32(0.14) * rough * (v3 - half)
         + F32(0.25) * rough * noise(rng.hash_seed(key, 15), U, V, times(n, 4), W, 8, 0.7)).astype(F32)
    if inputs.get("height") is not None:
        f = (f + F32(p["edges"]) * exposed(np.asarray(inputs["height"], F32), p["size"])).astype(F32)
    if inputs.get("density") is not None:
        d = np.clip(np.asarray(inputs["density"], F32), 0, 1)
        f = (f + F32(1.6) * (d - one) - F32(1.5) * (one - smooth(0.0, 0.12, d))).astype(F32)
    t = levels_of(f, 1.0 - p["amount"], 1.0 - p["amount"])[0]
    gx = (np.roll(f, -1, 1) - np.roll(f, 1, 1)) * half
    gy = (np.roll(f, -1, 0) - np.roll(f, 1, 0)) * half
    gone = np.clip((f - t) / np.maximum(np.sqrt(gx * gx + gy * gy), F32(1e-4)) + half, 0, 1).astype(F32)
    if p["amount"] <= 0:
        gone = np.zeros_like(gone)
    b = blur_field(gone, 0.05 * p["size"])
    edge = np.clip(F32(4) * b * (one - b), 0, 1).astype(F32)
    some = smooth(-0.05, 0.25, noise(rng.hash_seed(key, 16), U, V, n, W, 3, 0.5))                 # it curls in stretches
    floor = np.clip(F32(0.16) + F32(0.10) * (rng.u01(rng.hash2(h1, U32(5), U32(0))) - half) + F32(0.35) * noise(rng.hash_seed(key, 17), U, V, times(n, 2), W, 9, 0.6), 0, F32(0.3))
    skin = F32(0.75) + F32(0.25) * F32(p["curl"]) * edge * some
    return {"gone": gone, "edge": edge, "height": (skin + (floor - skin) * gone).astype(F32), "piece": h1}
