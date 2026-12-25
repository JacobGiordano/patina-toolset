"""What one sees of a part from far away, as arrays: which triangle, how far, from which side. For the checks and the comparison with an original."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from patina.shape.net import place

SIDES = {"front": (0, -1, 0), "back": (0, 1, 0), "left": (1, 0, 0), "right": (-1, 0, 0), "top": (0, 0, 1), "bottom": (0, 0, -1)}       # where one stands; the thing's own left is +x


@dataclass
class Seen:
    tri: np.ndarray                                      # (h, w) the triangle in front, -1 = nothing
    deep: np.ndarray                                     # (h, w) how far in front of the middle it lies, metres
    back: np.ndarray                                     # (h, w) it is seen from behind
    pixel: float                                         # metres
    frame: tuple                                         # (middle, x, y, z) of the picture in space
    pairs: np.ndarray                                    # (n, 3) triangle in front, one of the same direction right behind it, pixel number

    def at(self, i, j) -> np.ndarray:
        """Where the pixel (row i, column j) lies in space."""
        o, x, y, z = self.frame
        h, w = self.tri.shape
        return o + x * (np.asarray(j)[..., None] + 0.5 - w / 2) * self.pixel - y * (np.asarray(i)[..., None] + 0.5 - h / 2) * self.pixel + z * self.deep[i, j][..., None]


def seen(P: np.ndarray, T: np.ndarray, look, res: int = 320, box=None, near: float = 0.0, up=(0, 0, 1)) -> Seen:
    """look: from where (a direction out of the thing). box: (lowest, highest corner) that fills the picture. near: also finds pairs of faces that lie closer behind each other than this."""
    f = place((0, 0, 0), look, up)
    lo, hi = (P.min(0), P.max(0)) if box is None else (np.asarray(box[0], float), np.asarray(box[1], float))
    o = (lo + hi) / 2
    C = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])]) - o
    size = np.array([np.ptp(C @ f.x), np.ptp(C @ f.y)]) * 1.02 + 1e-9
    px = float(size.max()) / res
    w, h = np.maximum(np.ceil(size / px).astype(int), 1)
    Q = np.stack([(P - o) @ f.x / px + w / 2, h / 2 - (P - o) @ f.y / px, (P - o) @ f.z], 1)
    a, b, c = Q[T[:, 0]], Q[T[:, 1]], Q[T[:, 2]]
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    u0, u1 = np.ceil(np.minimum(np.minimum(a, b), c)[:, :2] - 0.5).astype(int), np.floor(np.maximum(np.maximum(a, b), c)[:, :2] - 0.5).astype(int)
    u0, u1 = np.maximum(u0, 0), np.minimum(u1, [w - 1, h - 1])
    n = np.maximum(u1 - u0 + 1, 0)
    k = np.where(np.abs(det) > 1e-12, n[:, 0] * n[:, 1], 0)
    pix, dep, who = [], [], []
    order = np.flatnonzero(k)
    for part in np.array_split(order, max(1, int(k.sum() // 4_000_000) + 1)):
        t = np.repeat(part, k[part])
        i = np.arange(len(t)) - np.repeat(np.cumsum(k[part]) - k[part], k[part])
        x, y = u0[t, 0] + i % n[t, 0], u0[t, 1] + i // n[t, 0]
        X, Y = x + 0.5, y + 0.5
        w1 = ((X - a[t, 0]) * (c[t, 1] - a[t, 1]) - (Y - a[t, 1]) * (c[t, 0] - a[t, 0])) / det[t]
        w2 = ((b[t, 0] - a[t, 0]) * (Y - a[t, 1]) - (b[t, 1] - a[t, 1]) * (X - a[t, 0])) / det[t]
        ok = (w1 >= 0) & (w2 >= 0) & (w1 + w2 <= 1)
        t, w1, w2 = t[ok], w1[ok], w2[ok]
        pix.append(y[ok] * w + x[ok])
        dep.append(a[t, 2] * (1 - w1 - w2) + b[t, 2] * w1 + c[t, 2] * w2)
        who.append(t)
    pix, dep, who = np.concatenate(pix or [np.zeros(0, int)]), np.concatenate(dep or [np.zeros(0)]), np.concatenate(who or [np.zeros(0, int)])
    tri, deep = np.full(w * h, -1), np.full(w * h, -np.inf)
    o2 = np.lexsort((-dep, pix))
    pix, dep, who = pix[o2], dep[o2], who[o2]
    first = np.r_[True, pix[1:] != pix[:-1]] if len(pix) else np.zeros(0, bool)
    tri[pix[first]], deep[pix[first]] = who[first], dep[first]
    pairs = np.zeros((0, 3), int)
    if near > 0 and len(pix) > 1:
        s = np.flatnonzero(first[:-1] & ~first[1:] & (dep[:-1] - dep[1:] < near) & ((det[who[:-1]] > 0) == (det[who[1:]] > 0)) & (who[:-1] != who[1:]))
        pairs = np.stack([who[s], who[s + 1], pix[s]], 1)
    return Seen(tri.reshape(h, w), deep.reshape(h, w), np.where(tri >= 0, det[tri] > 0, False).reshape(h, w), px, (o, f.x, f.y, f.z), pairs)


__all__ = ["SIDES", "Seen", "seen"]
