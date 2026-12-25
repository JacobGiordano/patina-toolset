"""New beside old: how far apart the surfaces are, and whether the outlines are the same from every side."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from patina.shape.ground import Surface
from patina.shape.net import Net, Part, area_of
from patina.shape.press import Work
from patina.shape.raster import SIDES, seen


@dataclass
class Difference:
    outline: dict[str, tuple[float, float, float]]       # side: (share of the outline's area that differs, widest strip in metres, what the old one has more)
    away: tuple[float, float, float]                     # of places on the old surface to the new one, metres: the middle one, 95 of 100 are nearer than this, the furthest
    worst: np.ndarray                                    # where the old surface is furthest from the new one
    masks: dict                                          # side: (old, new, metres per pixel)

    def lines(self) -> list[str]:
        out = [f"old surface to new: half of it within {self.away[0] * 1000:.1f} mm, 95 % within {self.away[1] * 1000:.1f} mm, at most {self.away[2] * 1000:.1f} mm at ("
               + ", ".join(f"{x:.3f}" for x in self.worst) + ")"]
        for k, (share, wide, _) in self.outline.items():
            out.append(f"outline from {'above' if k == 'top' else 'the ' + k}: {share:.1%} differs, at most {wide * 1000:.0f} mm wide")
        return out


def scattered(p: Part, n: int, seed: int = 1) -> np.ndarray:
    """n places, evenly spread over the surface."""
    A = p.corners
    a = np.concatenate([area_of(x.P, x.T) for x in p.nets])
    r = np.random.default_rng(seed)
    t = r.choice(len(A), n, p=a / a.sum())
    u, v = r.random(n), r.random(n)
    f = u + v > 1
    u, v = np.where(f, 1 - u, u), np.where(f, 1 - v, v)
    return A[t, 0] + (A[t, 1] - A[t, 0]) * u[:, None] + (A[t, 2] - A[t, 0]) * v[:, None]


def _flat(p: Part):
    P, T, k = [], [], 0
    for n in p.nets:
        P.append(n.P)
        T.append(n.T + k)
        k += len(n.P)
    return np.concatenate(P), np.concatenate(T)


def difference(old: Part, new: Part, sides=("front", "left", "top"), res: int = 700) -> Difference:
    from scipy.ndimage import distance_transform_edt

    box = np.minimum(old.lo, new.lo), np.maximum(old.hi, new.hi)
    outline, masks = {}, {}
    for s in sides:
        a, b = (seen(*_flat(p), SIDES[s], res, box) for p in (old, new))
        A, B = a.tri >= 0, b.tri >= 0
        d = A != B
        wide = float(distance_transform_edt(np.pad(d, 1)).max()) * 2 * a.pixel if d.any() else 0.0
        outline[s] = float(d.sum() / max(A.sum(), 1)), max(wide - a.pixel, 0.0), float((A & ~B).sum() / max(d.sum(), 1))
        masks[s] = A, B, a.pixel
    X = scattered(old, 6000)
    d = Surface.of(new).near(X)[2]
    return Difference(outline, (float(np.median(d)), float(np.quantile(d, 0.95)), float(d.max())), X[d.argmax()], masks)


def outline_picture(old: np.ndarray, new: np.ndarray, high: int):
    """Grey: both; red: only the old one; blue: only the new one."""
    from PIL import Image

    im = np.full((*old.shape, 3), 250, np.uint8)
    im[old & new] = 198
    im[old & ~new] = (205, 40, 40)
    im[new & ~old] = (40, 90, 215)
    k = high / im.shape[0]
    return Image.fromarray(im).resize((max(1, round(im.shape[1] * k)), high), Image.Resampling.BOX if k < 1 else Image.Resampling.NEAREST)


def coloured(p: Part, other: Part, most: float) -> Part:
    """The part, green where it lies on the other one, yellow to red where it is up to ``most`` metres off."""
    w = Work(p)
    step = float(np.linalg.norm(p.size)) / 90
    for _ in range(12):
        A, B, side = w._edges()
        bad = np.linalg.norm(A - B, axis=1) > step
        if not bad.any() or len(w.T) > 300_000:
            break
        w.halve(bad, side)
    d = np.clip(Surface.of(other).near(w.P)[2] / most, 0, 1)
    k = np.array([0, 0.15, 0.5, 1.0])
    c = np.stack([np.interp(d, k, x) for x in ((0.1, 0.35, 0.85, 0.75), (0.45, 0.55, 0.55, 0.03), (0.15, 0.1, 0.05, 0.02))], 1)
    return Part([Net(w.P, w.N, w.T, np.zeros((len(w.P), 2)), "white", c)])


__all__ = ["Difference", "coloured", "difference", "outline_picture", "scattered"]
