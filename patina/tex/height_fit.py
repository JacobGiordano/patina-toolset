"""How deep a height map is, read from the normal map of the same surface.

A height map is a picture of numbers without a unit, and what its metadata says about the unit is often wrong or missing. The normal
map has no such freedom: its slopes are rise over run. So the scale is the number that turns the slopes of the height map into those of
the normal map.

The two maps never agree at every size of detail. The finest texels hold sharpening, noise and grey level steps in one map and not in the
other; a plain fit over all texels reads that as depth (too deep when the normal map is the richer one, too shallow when the height
map has only a few grey levels). So both slopes are split into octaves (what is left of an average over 4, 8, 16 ... texels when the
average over twice as many is taken away), each octave gives its own scale, and the octaves count by how well the maps agree in them
(signal over noise, r^2 / (1 - r^2)). The two finest octaves are left out: there the difference of neighbouring texels is not the
slope any more, for a height map of any quality."""

from __future__ import annotations

import numpy as np

FIRST = 4             # texels: the finest average used
COARSEST = 8          # averages left across the map at the coarsest octave
STEEP = 0.5           # normal z under this (60 degrees): cliffs and undercuts, whose slope a height map cannot hold
AGREE = 0.3           # correlation an octave needs to count at all


def _half(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    a = a[:h, :w]
    return (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4


def octaves(height: np.ndarray, normal: np.ndarray, size=(1.0, 1.0)) -> list[tuple[int, float, float]]:
    """(texels averaged, scale, correlation) for every octave. height: (h, w), any numbers; normal: (h, w, 3), y down, need not be unit;
    size: width and height the maps cover. The scale is in size's unit for one step of height."""
    h, w = height.shape
    H = height.astype(np.float32)
    g = np.stack([(np.roll(H, -1, 1) - np.roll(H, 1, 1)) * (w / (2 * size[0])),
                  (np.roll(H, -1, 0) - np.roll(H, 1, 0)) * (h / (2 * size[1]))], -1)
    ln = np.sqrt((normal * normal).sum(-1))
    keep = normal[..., 2] > STEEP * ln
    z = np.where(keep, normal[..., 2], 1.0)
    s = np.stack([-normal[..., 0] / z, -normal[..., 1] / z], -1).astype(np.float32) * keep[..., None]
    g = g * keep[..., None]                 # 0 in both maps: says nothing about the scale
    out, k = [], 1
    while min(g.shape[:2]) >= 2 * COARSEST:
        g2, s2 = _half(g), _half(s)
        if k >= FIRST:
            up = lambda a: a.repeat(2, 0).repeat(2, 1)  # noqa: E731
            hh, ww = g2.shape[0] * 2, g2.shape[1] * 2
            a, b = (g[:hh, :ww] - up(g2)).astype(np.float64), (s[:hh, :ww] - up(s2)).astype(np.float64)
            gg, ss, gs = float((a * a).sum()), float((b * b).sum()), float((a * b).sum())
            if gg > 0 and ss > 0:
                out.append((k, gs / gg, gs / (gg * ss) ** 0.5))
        g, s, k = g2, s2, k * 2
    return out


def scale(height: np.ndarray, normal: np.ndarray, size=(1.0, 1.0)) -> tuple[float, float]:
    """(scale, agreement): what one step of height is in the unit of size, and the weighted correlation of the octaves it was read
    from. (0, 0) when the maps do not show the same relief."""
    found = [(sc, r) for _, sc, r in octaves(height, normal, size) if r >= AGREE]
    if not found:
        return 0.0, 0.0
    sc, r = np.array(found).T
    weight = r * r / np.maximum(1 - r * r, 1e-4)
    return float((sc * weight).sum() / weight.sum()), float((r * weight).sum() / weight.sum())
