"""Outlines of capitals, figures and signs, drawn from strokes with round ends as on cast and stamped plates."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from patina.shape import lines as L
from patina.shape.net import ShapeError, unit

# strokes on a field 4 wide and 6 high; * a round corner, @ a closed stroke
GLYPHS = {
    "A": "0,0 2,6 4,0|0.75,1.9 3.25,1.9", "B": "0,0 0,6 3.7,6* 3.7,3.1* 0,3.1|3,3.1 4,3.1* 4,0* 0,0", "C": "4,4.6 4,6* 0,6* 0,0* 4,0* 4,1.4", "D": "0,0 0,6 4,6* 4,0* 0,0",
    "E": "4,0 0,0 0,6 4,6|0,3.1 3.3,3.1", "F": "0,0 0,6 4,6|0,3.1 3.3,3.1", "G": "4,4.6 4,6* 0,6* 0,0* 4,0* 4,2.8 2.3,2.8", "H": "0,0 0,6|4,0 4,6|0,3 4,3", "I": "0,0 0,6",
    "J": "3,6 3,0* 0,0* 0,1.4", "K": "0,0 0,6|4,6 0,2.4|1.5,3.7 4,0", "L": "0,6 0,0 3.4,0", "M": "0,0 0,6 2.5,2 5,6 5,0", "N": "0,0 0,6 4,0 4,6", "O": "@0,0* 4,0* 4,6* 0,6*",
    "P": "0,0 0,6 4,6* 4,2.7* 0,2.7", "Q": "@0,0* 4,0* 4,6* 0,6*|2.5,1.5 4.2,-0.4", "R": "0,0 0,6 4,6* 4,2.7* 0,2.7|2,2.7 4,0", "S": "4,4.7 4,6* 0,6* 0,3.1* 4,3.1* 4,0* 0,0* 0,1.3",
    "T": "0,6 4,6|2,6 2,0", "U": "0,6 0,0* 4,0* 4,6", "V": "0,6 2,0 4,6", "W": "0,6 1.3,0 2.8,5 4.3,0 5.6,6", "X": "0,0 4,6|0,6 4,0", "Y": "0,6 2,2.8 4,6|2,2.8 2,0", "Z": "0,6 4,6 0,0 4,0",
    "0": "@0,0* 3.6,0* 3.6,6* 0,6*", "1": "0,4.7 1.4,6 1.4,0", "2": "0,4.7 0,6* 4,6* 4,3.3* 0,0 4,0", "3": "0,4.9 0,6* 3.8,6* 3.8,3.2* 1.4,3.2|2.6,3.2 4,3.2* 4,0* 0,0* 0,1.1",
    "4": "3,0 3,6 0,1.7 4,1.7", "5": "3.8,6 0,6 0,3.5 4,3.5* 4,0* 0,0* 0,1.2", "6": "3.8,4.9 3.8,6* 0,6* 0,0* 4,0* 4,3.4* 0,3.4", "7": "0,6 4,6 1.4,0",
    "8": "@0.2,3.2* 3.8,3.2* 3.8,6* 0.2,6*|@0,0* 4,0* 4,3.2* 0,3.2*", "9": "0.2,1.1 0.2,0* 4,0* 4,6* 0,6* 0,2.6* 4,2.6",
    "-": "0,3 2.4,3", ".": "0,0 0,0.01", ",": "0.3,0.2 0,-1", "/": "0,-0.4 3,6.4", ":": "0,1 0,1.01|0,4 0,4.01", "+": "0,3 3.2,3|1.6,1.4 1.6,4.6", "'": "0,4.8 0,6", "(": "1.2,7 0,5.2* 0,0.8* 1.2,-1",
    ")": "0,7 1.2,5.2* 1.2,0.8* 0,-1", "!": "0,2 0,6|0,0 0,0.01", "?": "0,4.8 0,6* 3.6,6* 3.6,3.6* 1.8,2.9* 1.8,1.9|1.8,0 1.8,0.01", "#": "0.9,0 1.5,6|2.9,0 3.5,6|0,1.9 4.2,1.9|0.2,4.1 4.4,4.1",
    "&": "4,0 0.5,4.4* 0.9,6* 2.8,6* 2.8,4.3* 0,2.4* 0,0* 3,0* 4,2.2",
}


def _strokes(text: str) -> list[np.ndarray]:
    out = []
    for s in text.split("|"):
        shut, w = s[0] == "@", s.lstrip("@").split()
        P = np.array([[float(x) for x in p.rstrip("*").split(",")] for p in w])
        r = np.array([1.5 if p.endswith("*") else 0.0 for p in w])
        P = L.rounded(P, r, closed=shut, n=6)
        out.append(np.concatenate([P, P[:1]]) if shut else P)
    return out


@lru_cache(512)
def glyph(c: str, weight: float, tol: float = 0.0035) -> tuple[list[tuple[np.ndarray, list[np.ndarray]]], float]:
    """[(outline, holes)] of a letter one metre high, and how wide it is. tol: how far the outline may be off."""
    if c == " ":
        return [], 0.32
    if c not in GLYPHS:
        raise ShapeError(f"letters: there is no {c!r}; capitals, figures and - . , / : + & ' ( ) ! ? #")
    h = weight / 2
    S = [s * (1 - weight) / 6 + h for s in _strokes(GLYPHS[c])]

    def far(P):
        return np.min([L.to_line(P, s) for s in S], 0) - h

    A = np.concatenate(S)
    step = weight / 6
    lo, hi = A.min(0) - h - 2.3 * step, A.max(0) + h + 2.3 * step
    n = np.ceil((hi - lo) / step).astype(int) + 1
    G = np.stack(np.meshgrid(lo[0] + np.arange(n[0]) * step, lo[1] + np.arange(n[1]) * step, indexing="ij"), -1)
    f = far(G.reshape(-1, 2)).reshape(n)
    f = np.where(np.abs(f) < 1e-9, 1e-9, f)
    nxt: dict = {}                                       # marching squares: each crossing leads to the next, the ink on the left
    ink = f < 0

    def cross(a, b):
        return (a, b) if a < b else (b, a)

    for i in range(n[0] - 1):
        for j in range(n[1] - 1):
            q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            k = [bool(ink[x]) for x in q]
            if all(k) or not any(k):
                continue
            out_ = [m for m in range(4) if k[m] and not k[(m + 1) % 4]]                               # sides (counter-clockwise) where the ink ends
            in_ = [m for m in range(4) if not k[m] and k[(m + 1) % 4]]
            for m in out_:                               # the ink is on the left: from where it ends to where it began
                e = min(in_, key=lambda x, m=m: (m - x) % 4)
                nxt[cross(q[m], q[(m + 1) % 4])] = cross(q[e], q[(e + 1) % 4])
    rings = []
    while nxt:
        a = next(iter(nxt))
        ring = []
        while a in nxt:
            ring.append(a)
            a = nxt.pop(a)
        P = np.array([G[x] + (G[y] - G[x]) * (f[x] / (f[x] - f[y])) for x, y in ring])
        for _ in range(3):                               # onto the true outline
            e = 1e-5
            g = np.stack([far(P + [e, 0]) - far(P - [e, 0]), far(P + [0, e]) - far(P - [0, e])], 1) / (2 * e)
            P = P - unit(g) * far(P)[:, None]
        k = int(np.linalg.norm(P - P[0], axis=1).argmax())
        two = [L.simple(np.concatenate([P, P[:1]])[a:b + 1], tol) for a, b in ((0, k), (k, len(P)))]
        rings.append(np.concatenate([two[0][:-1], two[1][:-1]]))
    outer, holes = [r for r in rings if L.area2(r) > 0], [r for r in rings if L.area2(r) < 0]
    return [(o, [q[::-1] for q in holes if L.inside(q[:1], o)[0]]) for o in outer], float(A[:, 0].max() + h)


def word(text: str, weight: float, tol: float = 0.0035) -> list:
    return [glyph(c, float(weight), tol) for c in text.upper()]


__all__ = ["GLYPHS", "glyph", "word"]
