"""numpy reference for erode, dilate and edge_detect (grey-scale morphology over a disc).

The disc of radius r texels is a stack of rows: for dy in [-R, R] (R = floor(r)) the
row half-width is w = floor(sqrt(r^2 - dy^2)). The reference takes the min/max over
exactly those texels (brute force). The GPU computes the same set exactly with a
horizontal sparse table (min over windows of 2^k texels) plus, per row, two
overlapping windows; ``morph_groups`` is the host plan both share.

On top of the texels, K bilinear samples on the circle of radius r (``ring_table``)
join the min/max. They make the disc's reach exactly r in every sampled direction
instead of the texel-quantised row widths, so the result moves smoothly with r and
looks the same at every resolution (a whole-texel disc is up to half a texel short,
which on a slope of 0.2 per texel is a 0.1 error). They also give hard masks an
anti-aliased grown or shrunk edge. r = 0 leaves the input unchanged.
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference.spatial import F32, like_input, roll_get, sample_off


def disc_rows(r: float) -> list[tuple[int, int]]:
    """[(dy, half_width)] of the disc of radius r texels (r < 1: the texel itself)."""
    r = max(float(r), 0.0)
    R = int(math.floor(r + 1e-6))
    rows = []
    for dy in range(-R, R + 1):
        w = int(math.floor(math.sqrt(max(r * r - dy * dy, 0.0)) + 1e-6))
        rows.append((dy, w))
    return rows


def morph_groups(r: float) -> dict[int, np.ndarray]:
    """{level k: float32 rows (dy, w, 0, 0)}: rows whose window 2w+1 uses windows of 2^k."""
    groups: dict[int, list] = {}
    for dy, w in disc_rows(r):
        k = int(math.floor(math.log2(2 * w + 1)))
        groups.setdefault(k, []).append((dy, w, 0.0, 0.0))
    return {k: np.asarray(v, dtype=F32) for k, v in sorted(groups.items())}


def ring_table(r: float) -> np.ndarray:
    """(K, 4) float32 rows (ox, oy, 0, 0): K = clamp(ceil(2 pi r), 8, 64) points at radius r."""
    r = max(float(r), 0.0)
    k = int(min(max(math.ceil(2.0 * math.pi * r), 8), 64))
    a = 2.0 * math.pi * np.arange(k) / k
    return np.stack([r * np.cos(a), r * np.sin(a), np.zeros(k), np.zeros(k)], axis=-1).astype(F32)


def morph_field(img: np.ndarray, r: float, op: str) -> np.ndarray:
    f = np.minimum if op == "min" else np.maximum
    img = np.asarray(img, dtype=F32)
    acc = None
    for dy, w in disc_rows(r):
        for dx in range(-w, w + 1):
            v = roll_get(img, dy, dx)
            acc = v if acc is None else f(acc, v)
    for ox, oy, _, _ in ring_table(r):
        acc = f(acc, sample_off(img, oy, ox))
    return acc.astype(F32)


def erode(ctx, inputs, params):
    return {"out": like_input(ctx, "x", inputs["x"], morph_field(inputs["x"], params["radius"], "min"))}


def dilate(ctx, inputs, params):
    return {"out": like_input(ctx, "x", inputs["x"], morph_field(inputs["x"], params["radius"], "max"))}


def edge_detect(ctx, inputs, params):
    r = 0.5 * float(params["width"])
    x = inputs["x"]
    return {"out": like_input(ctx, "x", x, morph_field(x, r, "max") - morph_field(x, r, "min"))}
