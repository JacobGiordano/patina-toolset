"""numpy reference for the seep node (patina/tex/wgsl/filter/seep_march.wgsl, then the shared
pattern/patch_edge.wgsl).

A stain that spreads one way from a source (joints, edges, cracks, rivets): efflorescence rising
from mortar joints, rust and water runs below a ledge, a tide line of rising damp. The source
stays crisp; the stain fades along the direction, ends in fingers of different lengths and has
a broken, crisp front.

Pass 1 (march), per texel p, d = (cos angle, sin angle), lengths in texels:

- reach ``Lp = length * (1 - fingers * f(p))``, times length_by(p) when bound (at least 1e-3).
  f is smooth value noise, 0.55 of one octave with ``nf = clamp(round(1 / finger_width), 1,
  512)`` cells across the flow plus 0.45 of one with nf // 4 (at least 1), both with
  ``na = clamp(round(0.5 / length), 1, 64)`` cells along it (whole numbers, so it tiles),
  contrast raised with a smoothstep from 0.15 to 0.85; the flow
  axis is x when |cos angle| > |sin angle|, else y. Every column of the stain gets its own reach,
  so the front breaks into fingers.
- ``e = max_k (2 x(p - d s_k) - 1 - s_k / Lp)`` over ``s_k = k length / n``, k = 0..n,
  ``n = clamp(ceil(length), 1, 256)``, x read bilinearly: 1 on the source, falling linearly to 0
  where the reach ends, below 0 beyond (-1 and lower far from any source; clamped at -1).
- broken front: ``G = e + edge * 0.6 * N * clamp(2 e + 1, 0, 1)``, N the colonies edge noise
  (from ``nb = clamp(round(0.5 / finger_width), 1, 128)`` cells per tile), Gs the same with its
  coarse octaves. The gate keeps far texels free of specks.
- ``out = clamp(e, 0, 1)^falloff * clamp(0.5 + G * Lp, 0, 1)`` (falloff 0: no fade).

Pass 2 is colonies' patch_edge on (G, Gs) with interior = out: mask (crisp, one texel wide),
front (the colonies rim: 1 on the front and along the sides, fading inwards over front_width)
and height (a crust rising from the front over front_width, thicker towards the source).
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.colonies import edge_noise2, patch_edge, smoothstep01, texel_coords
from patina.tex.reference.spatial import sample_off
from patina.tex.reference.value_noise import lattice_offset, value_at

F32 = np.float32


def steps(length_texels: float) -> int:
    return int(min(max(math.ceil(np.float32(length_texels)), 1), 256))


def finger_cells(finger_tex: float, length_tex: float, w: int):
    """(across, along, edge-noise) cell counts per tile."""
    fw = float(np.float32(finger_tex)) / float(w)
    ln = float(np.float32(length_tex)) / float(w)
    nf = int(min(max(round(1.0 / fw), 1), 512))
    na = int(min(max(round(0.5 / max(ln, 1e-6)), 1), 64))
    nb = int(min(max(round(0.5 / fw), 1), 128))
    return nf, na, nb


def vertical(angle_deg: float) -> bool:
    a = math.radians(float(np.float32(angle_deg)))
    return abs(math.sin(a)) >= abs(math.cos(a))


def _finger_octave(sf, u, v, across: int, along: int, vert: bool):
    fx, fy = (across, along) if vert else (along, across)
    ox, oy = lattice_offset(sf)
    U = (u * F32(fx) + ox).astype(F32)
    V = (v * F32(fy) + oy).astype(F32)
    return value_at(sf, U, V, fx, fy, "smooth")


def seep_march(ctx, src, length_by, params):
    """Pass 1: (G, Gs, out)."""
    w, h = ctx.size
    s = rng.hash_seed(ctx.seed, params["seed"])
    length = F32(params["length"])
    nf, na, nb = finger_cells(params["finger_width"], length, w)
    vert = vertical(params["angle"])
    u, v = texel_coords(w, h)
    f = (F32(0.55) * _finger_octave(rng.hash_seed(s, 0xF1), u, v, nf, na, vert)
         + F32(0.45) * _finger_octave(rng.hash_seed(s, 0xF2), u, v, max(nf // 4, 1), na, vert))
    f = smoothstep01((f.astype(F32) - F32(0.15)) / F32(0.7))
    Lp = (length * (F32(1.0) - F32(params["fingers"]) * f)).astype(F32)
    if length_by is not None:
        Lp = (Lp * np.clip(length_by, F32(0.0), F32(1.0))).astype(F32)
    Lp = np.maximum(Lp, F32(1e-3)).astype(F32)
    n = steps(length)
    a = F32(F32(params["angle"]) * F32(0.017453292))
    dx, dy = F32(np.cos(a)), F32(np.sin(a))
    stp = F32(length / F32(n))
    e = np.full((h, w), F32(-1.0), F32)
    for k in range(n + 1):
        sk = F32(F32(k) * stp)
        off = F32(-sk)
        x = src if k == 0 else sample_off(src, F32(dy * off), F32(dx * off))
        e = np.maximum(e, ((F32(2.0) * x - F32(1.0)) - sk / Lp).astype(F32))
    N, Ns = edge_noise2(rng.hash_seed(s, 0xED), u, v, nb, min(w, h))
    gate = np.clip(F32(2.0) * e + F32(1.0), F32(0.0), F32(1.0)).astype(F32)
    amp = F32(F32(params["edge"]) * F32(0.6))
    G = (e + amp * N * gate).astype(F32)
    Gs = (e + amp * Ns * gate).astype(F32)
    tail = np.clip(e, F32(0.0), F32(1.0)).astype(F32)
    fo = F32(params["falloff"])
    if fo != F32(0.0):
        with np.errstate(divide="ignore"):
            tail = np.where(tail > 0, np.power(tail, fo), F32(0.0)).astype(F32)
    else:
        tail = np.where(e > 0, F32(1.0), F32(0.0)).astype(F32)
    out = (tail * np.clip(F32(0.5) + G * Lp, F32(0.0), F32(1.0))).astype(F32)
    return G, Gs, out


def seep(ctx, inputs, params):
    src = np.asarray(inputs["source"], F32)
    length_by = inputs.get("length_by")
    if length_by is not None:
        length_by = np.asarray(length_by, F32)
    G, Gs, out = seep_march(ctx, src, length_by, params)
    mask, front, height = patch_edge(G, Gs, out, params["front_width"])
    return {"out": out, "mask": mask, "front": front, "height": height}
