"""numpy reference for the shape node (patina/tex/wgsl/shape/shape.wgsl).

Signed distances follow Inigo Quilez's 2D SDF formulas (MIT), in texels;
the shape is wrapped by taking the nearest periodic copy of the centre.
"""

from __future__ import annotations

import numpy as np

F32 = np.float32
SHAPES = ("disc", "rectangle", "rounded_rect", "polygon", "star", "ellipse", "lozenge")
PI = F32(3.14159265)


def fmod_floor(x, y):
    return (x - y * np.floor(x / y)).astype(F32)


def sd_box(px, py, bx, by):
    dx = np.abs(px) - bx
    dy = np.abs(py) - by
    ox = np.maximum(dx, F32(0.0))
    oy = np.maximum(dy, F32(0.0))
    return (np.sqrt(ox * ox + oy * oy) + np.minimum(np.maximum(dx, dy), F32(0.0))).astype(F32)


def sd_star(px, py, rad, n, m):
    """n-pointed star, circumradius rad; m = 2 is the regular polygon, larger m thinner
    spikes (m = n would be zero width). The +y axis passes through an edge midpoint."""
    an = PI / F32(n)
    en = PI / F32(m)
    acx, acy = np.cos(an).astype(F32), np.sin(an).astype(F32)
    ecx, ecy = np.cos(en).astype(F32), np.sin(en).astype(F32)
    ax = np.abs(px).astype(F32)
    ay = py
    bn = (fmod_floor(np.arctan2(ax, ay).astype(F32), F32(2.0) * an) - an).astype(F32)
    ln = np.sqrt(ax * ax + ay * ay).astype(F32)
    qx = (ln * np.cos(bn)).astype(F32)
    qy = (ln * np.abs(np.sin(bn))).astype(F32)
    qx = qx - rad * acx
    qy = qy - rad * acy
    k = np.clip(-(qx * ecx + qy * ecy), F32(0.0), rad * acy / ecy).astype(F32)
    qx = qx + ecx * k
    qy = qy + ecy * k
    return (np.sqrt(qx * qx + qy * qy) * np.sign(qx)).astype(F32)


def sd_ellipse(px, py, hx, hy):
    """Approximate signed distance to an ellipse with half axes hx, hy (iq's k0 (k0 - 1) / k1;
    exact on the axes, within a few % elsewhere)."""
    hx = max(F32(hx), F32(1e-3))
    hy = max(F32(hy), F32(1e-3))
    ax = (px / hx).astype(F32)
    ay = (py / hy).astype(F32)
    k0 = np.sqrt(ax * ax + ay * ay).astype(F32)
    bx = (px / (hx * hx)).astype(F32)
    by = (py / (hy * hy)).astype(F32)
    k1 = np.maximum(np.sqrt(bx * bx + by * by).astype(F32), F32(1e-6))
    return np.maximum((k0 * (k0 - F32(1.0)) / k1).astype(F32), -min(hx, hy)).astype(F32)


def sd_lozenge(px, py, hx, hy, roundness):
    """Rhombus with half diagonals hx, hy (iq's sdRhombus), corners rounded by roundness times
    the smaller half diagonal, the outer size kept."""
    hx = max(F32(hx), F32(1e-3))
    hy = max(F32(hy), F32(1e-3))
    rr = F32(F32(roundness) * min(hx, hy) * F32(0.5))
    bx = max(F32(hx - rr), F32(1e-3))
    by = max(F32(hy - rr), F32(1e-3))
    qx = np.abs(px).astype(F32)
    qy = np.abs(py).astype(F32)
    h = np.clip(((bx - F32(2.0) * qx) * bx - (by - F32(2.0) * qy) * by) / (bx * bx + by * by),
                F32(-1.0), F32(1.0)).astype(F32)
    dx = (qx - F32(0.5) * bx * (F32(1.0) - h)).astype(F32)
    dy = (qy - F32(0.5) * by * (F32(1.0) + h)).astype(F32)
    d = np.sqrt(dx * dx + dy * dy).astype(F32)
    sg = np.sign((qx * by + qy * bx) - bx * by).astype(F32)
    return (d * sg - rr).astype(F32)


def shape_sdf(shape, px, py, sx, sy, sides, depth, roundness):
    """Signed distance in texels; (sx, sy) full size in texels."""
    hx, hy = F32(0.5) * sx, F32(0.5) * sy
    if shape == "disc":
        return (np.sqrt(px * px + py * py) - hx).astype(F32)
    if shape == "rectangle":
        return sd_box(px, py, hx, hy)
    if shape == "rounded_rect":
        rr = F32(roundness) * min(hx, hy)
        return (sd_box(px, py, hx - rr, hy - rr) - rr).astype(F32)
    if shape == "ellipse":
        return sd_ellipse(px, py, hx, hy)
    if shape == "lozenge":
        return sd_lozenge(px, py, hx, hy, roundness)
    if shape == "polygon":       # -py: a corner points up (-y) for odd counts
        return sd_star(px, -py, hx, sides, F32(2.0))
    return sd_star(px, -py, hx, sides, star_m(sides, depth))


def star_m(sides, depth):
    """iq's star parameter m from star_depth: 2 (polygon) to 2 + 0.85 (n - 2)."""
    return (F32(2.0) + F32(depth) * F32(0.85) * F32(sides - 2)).astype(F32)


def wrapped_local(w, h, center, rotation_deg):
    """Texel-centre offsets from the nearest periodic copy of center, rotated (texels)."""
    W, H = F32(w), F32(h)
    x = (np.arange(w, dtype=F32) + F32(0.5)) - F32(center[0]) * W
    y = (np.arange(h, dtype=F32) + F32(0.5)) - F32(center[1]) * H
    x = (x - W * np.floor(x / W + F32(0.5))).astype(F32)
    y = (y - H * np.floor(y / H + F32(0.5))).astype(F32)
    X, Y = np.meshgrid(x, y, indexing="xy")
    a = (F32(rotation_deg) * F32(0.017453292)).astype(F32)
    c, s = np.cos(a).astype(F32), np.sin(a).astype(F32)
    return (c * X + s * Y).astype(F32), (-s * X + c * Y).astype(F32)


def shape(ctx, inputs, params):
    w, h = ctx.size
    W = F32(w)
    px, py = wrapped_local(w, h, params["center"], params["rotation"])
    sx = F32(params["size"][0]) * W
    sy = F32(params["size"][1]) * W
    d = shape_sdf(params["shape"], px, py, sx, sy, int(params["sides"]),
                  params["star_depth"], params["roundness"])
    fw = max(F32(params["softness"]), F32(1.0))
    mask = np.clip(F32(0.5) - d / fw, F32(0.0), F32(1.0)).astype(F32)
    return {"mask": mask, "sdf": (d / W).astype(F32)}
