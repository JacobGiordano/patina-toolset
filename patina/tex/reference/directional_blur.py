"""numpy reference for directional_blur: box blur along a line through each texel.

The taps (shared with the node through ``dblur_table``) run from -length/2 to
+length/2 along (cos a, -sin a), at most 1 texel apart (capped at MAX_TAPS),
with trapezoid weights (half weight at both ends) so the result changes
smoothly with length. Read bilinearly, wrapped.
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference.spatial import F32, like_input, sample_off

MAX_TAPS = 257


def dblur_table(angle_deg: float, length: float) -> np.ndarray:
    """(n, 4) float32 rows (ox, oy, weight, 0); length in texels."""
    L = float(length)
    if L < 1e-3:
        return np.asarray([[0.0, 0.0, 1.0, 0.0]], dtype=F32)
    n = min(int(math.ceil(L)) + 1, MAX_TAPS)
    a = math.radians(float(angle_deg))
    dx, dy = math.cos(a), -math.sin(a)
    t = np.linspace(-0.5 * L, 0.5 * L, n)
    w = np.ones(n)
    w[0] = w[-1] = 0.5
    w /= w.sum()
    rows = np.stack([dx * t, dy * t, w, np.zeros(n)], axis=-1)
    return rows.astype(F32)


def directional_blur(ctx, inputs, params):
    x = np.asarray(inputs["x"], dtype=F32)
    tab = dblur_table(params["angle"], params["length"])
    acc = np.zeros_like(x)
    for ox, oy, w, _ in tab:
        acc = acc + w * sample_off(x, oy, ox)
    return {"out": like_input(ctx, "x", x, acc)}
