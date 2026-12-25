"""numpy mirror of openpbr.wgsl, the BSDF of every lit preview (model and sources: see there). The tests check the shader against
it, and it against the white furnace: a white surface in white light must come out white at every roughness and angle."""

from __future__ import annotations

from pathlib import Path

import numpy as np

SHADER = Path(__file__).with_name("openpbr.wgsl")
IOR, F0, DIFFUSE_ROUGHNESS = 1.5, 0.04, 1.0
FON_1, FON_2 = 0.5 - 2 / (3 * np.pi), 2 / 3 - 28 / (15 * np.pi)


def source() -> str:
    """The shared WGSL, to put in front of a preview shader."""
    return SHADER.read_text() + "\n"


def fresnel(mu, ior=IOR):
    t = np.sqrt(np.maximum(1 - (1 - mu * mu) / (ior * ior), 0))
    s, p = (mu - ior * t) / (mu + ior * t), (ior * mu - t) / (ior * mu + t)
    return 0.5 * (s * s + p * p)


def fon_albedo(mu, r):
    c = 1 - mu
    return (1 + r * c * (0.0571085289 + c * (0.491881867 + c * (-0.332181442 + c * 0.0714429953)))) / (1 + FON_1 * r)


def eon_ms(rho, r):
    avg = (1 + FON_2 * r) / (1 + FON_1 * r)
    return rho * rho * avg / (1 - rho * (1 - avg))


def eon(rho, r, ndl, ndv, ldv):
    s = ldv - ndl * ndv
    st = np.where(s > 0, s / np.maximum(np.maximum(ndl, ndv), 1e-6), s)
    avg = (1 + FON_2 * r) / (1 + FON_1 * r)
    ms = eon_ms(rho, r) * np.maximum(1 - fon_albedo(ndv, r), 1e-7) * np.maximum(1 - fon_albedo(ndl, r), 1e-7) / np.maximum(1 - avg, 1e-7)
    return (rho * (1 + r * st) / (1 + FON_1 * r) + ms) / np.pi


def lookup(lut, ndv, rough):
    """Bilinear lookup as the shader does it; lut (n, n, 3): x = N.V, y = roughness."""
    n = lut.shape[0]
    x, y = np.clip(ndv, 0, 1) * (n - 1), np.clip(rough, 0, 1) * (n - 1)
    fx, fy = np.floor(x), np.floor(y)
    x0, x1, y0, y1 = (np.clip(v, 0, n - 1).astype(int) for v in (fx, fx + 1, fy, fy + 1))
    tx, ty = (x - fx)[..., None], (y - fy)[..., None]
    return (lut[y0, x0] * (1 - tx) + lut[y0, x1] * tx) * (1 - ty) + (lut[y1, x0] * (1 - tx) + lut[y1, x1] * tx) * ty


def lost(lut):
    e = np.clip(lut[..., 0] + lut[..., 1], 1e-3, 1)
    return (1 - e) / e


def direct(base, metal, rough, lut, n, v, l):  # noqa: E741  the usual names
    """BSDF x cosine. base (..., 3); metal, rough (...); lut (..., 3) = lookup(N.V, rough); unit vectors (..., 3)."""
    dot = lambda a, b: (a * b).sum(-1)  # noqa: E731
    ndl, ndv = dot(n, l), np.maximum(dot(n, v), 1e-4)
    h = v + l
    h = h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-9)
    ndh, vdh = np.maximum(dot(n, h), 0), np.clip(dot(v, h), 0, 1)
    a2 = np.maximum(rough * rough, 4e-4) ** 2
    dd = ndh * ndh * (a2 - 1) + 1
    up = np.maximum(ndl, 0)
    dg = a2 / (np.pi * dd * dd) * 0.5 / np.maximum(up * np.sqrt(ndv * ndv * (1 - a2) + a2) + ndv * np.sqrt(up * up * (1 - a2) + a2), 1e-6)
    ls = lost(lut)
    fm = base + (1 - base) * ((1 - vdh) ** 5)[..., None]
    fd = 1 + F0 * ls
    mt = dg[..., None] * fm * (1 + base * ls[..., None])
    r = (rough * DIFFUSE_ROUGHNESS)[..., None]
    di = (dg * fresnel(vdh) * fd)[..., None] + np.maximum(1 - lut[..., 2] * fd, 0)[..., None] * eon(
        base, r, up[..., None], ndv[..., None], dot(l, v)[..., None])
    m = np.asarray(metal)[..., None]
    return np.where((ndl > 0)[..., None], (di * (1 - m) + mt * m) * up[..., None], 0.0)
