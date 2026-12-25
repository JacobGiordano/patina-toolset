"""numpy reference for the waves node, plus the wave maths shared by rings,
interference and gradient (patina/tex/wgsl/pattern/waves.wgsl and siblings).

Conventions shared by every wave-shaped node:

- Phase ``t`` is in cycles. ``wave_shape`` adds 1/8 cycle before it applies the
  shape, so at ``phase = 0`` no peak, trough, edge or jump sits on the tile
  border (they sit at 1/8 + k/4 cycles). Tiling is exact for every phase; the
  offset only keeps hard features off the border column.
- Straight waves use an exact integer phase: ``(k * (2x + 1)) mod 2W`` over
  ``2W`` is the phase of the texel centre with no rounding, so the wave wraps
  bit-exactly and large frequencies lose no precision.
- Radial waves use the periodic distance ``periodic_rho``: exactly Euclidean
  up to 0.3 tile from the centre per axis, then rounded off so it is flat at
  the tile border and C1 everywhere (a true wrapped distance has a crease along
  the line opposite the centre).
"""

from __future__ import annotations

import math

import numpy as np

F32 = np.float32
SHAPES = ("sine", "triangle", "saw", "square")
TWO_PI = F32(6.2831853)
PI = F32(3.14159265)


def frac(x):
    x = np.asarray(x, dtype=F32)
    return (x - np.floor(x)).astype(F32)


def exact_phase(k: int, n: int, length: int):
    """Phase in cycles of texel centres 0..length-1 for k cycles per tile (exact)."""
    i = np.arange(length, dtype=np.int64)
    a = np.mod(np.int64(k) * (2 * i + 1), 2 * n)
    return a.astype(F32) / F32(2 * n)


def plane_phase(kx: int, ky: int, w: int, h: int):
    """(h, w) array: kx * u + ky * v in cycles, exact up to the final add."""
    a = exact_phase(kx, w, w)
    b = exact_phase(ky, h, h)
    return (a[None, :] + b[:, None]).astype(F32)


def wave_shape(t, shape: str, w):
    """Shape of phase t (cycles); w = edge width in cycles for saw/square (0 < w <= 0.5)."""
    t = np.asarray(t, dtype=F32)
    w = np.asarray(w, dtype=F32)
    tp = (t + F32(0.125)).astype(F32)
    s = frac(tp)
    one, half = F32(1.0), F32(0.5)
    if shape == "sine":
        return (half + half * np.sin(TWO_PI * s)).astype(F32)
    if shape == "triangle":
        return (one - F32(2.0) * np.abs(frac(s + F32(0.25)) - half)).astype(F32)
    if shape == "square":
        q = frac(s + F32(0.25)) - half
        return np.clip(half + (F32(0.25) - np.abs(q)) / w, F32(0.0), one).astype(F32)
    if shape == "saw":
        h = half * w
        a = s - h
        b = s + h
        lo = (-(a * a * half + a) + b * b * half) / w
        bm = b - one
        hi = ((one - a * a) * half + bm * bm * half) / w
        return np.where(s < h, lo, np.where(s > one - h, hi, s)).astype(F32)
    raise ValueError(f"unknown wave shape {shape!r}")


def edge_width(softness, footprint):
    """Edge width in cycles: the texel footprint, or softness if wider; at most 0.5."""
    return np.minimum(np.maximum(F32(softness), F32(footprint)), F32(0.5)).astype(F32)


def texel_uv(n: int):
    return ((np.arange(n, dtype=F32) + F32(0.5)) / F32(n)).astype(F32)


RHO_S0 = F32(0.3)            # periodic distance is exactly Euclidean up to this offset per axis
RHO_A = F32(0.15)            # 0.5 * S0
RHO_B = F32(1.5)             # S0 / (0.5 - S0)


def periodic_sq(d):
    """Periodic, C1 stand-in for d^2 per axis: exactly d^2 for |d| <= 0.3 (d wrapped to
    [-0.5, 0.5)), then A - B (0.5 - |d|)^2, flat at the tile border."""
    d = np.asarray(d, dtype=F32)
    w = np.abs((d - np.floor(d + F32(0.5))).astype(F32)).astype(F32)
    e = (F32(0.5) - w).astype(F32)
    return np.where(w <= RHO_S0, w * w, RHO_A - RHO_B * e * e).astype(F32)


def periodic_rho(w: int, h: int, cx: float, cy: float):
    """Periodic distance from (cx, cy) in tile units, shape (h, w): true circles up to 0.3,
    then rounded off so it wraps smoothly (C1); 0.39 at edge midpoints, 0.55 at corners."""
    fx = periodic_sq(texel_uv(w) - F32(cx))
    fy = periodic_sq(texel_uv(h) - F32(cy))
    return np.sqrt((fx[None, :] + fy[:, None]).astype(F32)).astype(F32)


# --------------------------------------------------------------------------
# Angle snapping (waves with cycles > 0)


def snap_wave_vector(angle_deg: float, cycles: int) -> tuple[int, int]:
    """Nearest tileable integer wave vector to `cycles` cycles per tile along `angle_deg`.

    Angle 0 points along +x (the stripes run up and down), 90 along +y (down
    the image). Cost = angle error in radians + |ln(|k| / cycles)|; ties go to
    the shorter vector, then the smaller (kx, ky). Host-only maths.
    """
    if cycles <= 0:
        return (0, 0)
    a = math.radians(angle_deg)
    tx, ty = cycles * math.cos(a), cycles * math.sin(a)
    best = None
    r = min(64, int(math.ceil(cycles * 1.5)) + 1)
    for kx in range(-r, r + 1):
        for ky in range(-r, r + 1):
            if kx == 0 and ky == 0:
                continue
            m = math.hypot(kx, ky)
            cosang = max(-1.0, min(1.0, (kx * tx + ky * ty) / (m * cycles)))
            cost = math.acos(cosang) + abs(math.log(m / cycles))
            key = (round(cost, 12), m, kx, ky)
            if best is None or key < best[0]:
                best = (key, (kx, ky))
    return best[1]


def snapped_angle(kx: int, ky: int) -> tuple[float, float]:
    """(angle in degrees, cycles per tile) of an integer wave vector."""
    return math.degrees(math.atan2(ky, kx)), math.hypot(kx, ky)


def waves_vector(params) -> tuple[int, int]:
    """The integer wave vector the waves node renders, from its params."""
    if int(params["cycles"]) > 0:
        return snap_wave_vector(float(params["angle"]), int(params["cycles"]))
    kx, ky = params["freq"]
    return int(kx), int(ky)


def waves_warnings(params) -> list[dict]:
    """W260 when angle + cycles were snapped (reported through plan.warn by the waves node)."""
    if int(params["cycles"]) <= 0:
        return []
    kx, ky = waves_vector(params)
    ang, mag = snapped_angle(kx, ky)
    want = float(params["angle"])
    diff = (ang - want + 180.0) % 360.0 - 180.0
    if abs(diff) < 0.05 and abs(mag - int(params["cycles"])) < 1e-6:
        return []
    return [{
        "code": "W260", "severity": "warning",
        "message": (f"waves: angle {want:g} with {int(params['cycles'])} cycles snapped to "
                    f"freq=({kx}, {ky}), angle {ang:.2f}, {mag:.2f} cycles per tile, so it tiles"),
        "hint": f"write freq=({kx}, {ky}) to get this direction without the warning",
    }]


# --------------------------------------------------------------------------
# The waves node


def waves(ctx, inputs, params):
    w, h = ctx.size
    kx, ky = waves_vector(params)
    t = (plane_phase(kx, ky, w, h) + F32(params["phase"])).astype(F32)
    fp = F32(math.sqrt(float(kx * kx + ky * ky))) / F32(w)
    ew = edge_width(params["softness"], fp)
    return {"out": wave_shape(t, params["shape"], ew)}
