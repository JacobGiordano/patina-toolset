"""numpy reference for by_place (patina/tex/wgsl/pattern/by_place.wgsl): a coarse table of values or colours spread over the tile.

The table is text, one line per row, top row first, every row the same number of cells:

* ``0.2 0.5 0.9``            numbers (0 to 1; with kind="brightness" 0 to 255, as a picture stores them)
* ``x33a07fe6``              the same as pairs of hex digits, two per cell (00 = 0, ff = 1 or 255); what ``patina measure`` writes
* ``#7a5a40 #665544``        colours, or run together ``#7a5a40665544``

1. where: the point is moved by gradient noise of about the cells' size, up to ``ragged`` cells: borders wander and break up.
2. between the middles of the cells: Catmull-Rom over 4 x 4 cells (goes through every value), kept inside what those cells hold. ``soft`` is the
   share of the way from one middle to the next that the change takes; 0 = hard steps, one texel wide.
"""

from __future__ import annotations

import re

import numpy as np

from patina.tex.reference import fractal, rng

F32 = np.float32
MAX_CELLS = 96                      # per side: this is for large areas, detail is made, not copied
OCTAVES = 6


class GridError(ValueError):
    """A table that cannot be read; ``line`` counts from 1."""

    def __init__(self, line: int, message: str, hint: str = ""):
        super().__init__(f"row {line}: {message}")
        self.line, self.message, self.hint = line, message, hint


def _linear(v):
    """what a picture stores (0..1) -> linear light"""
    v = np.asarray(v, np.float64)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def read(text: str) -> tuple[np.ndarray, bool]:
    """(rows, columns, 1 or 3) numbers as written (hex pairs as 0..1, plain numbers as they are) and whether they are colours."""
    rows, colour = [], None
    for n, raw in enumerate(str(text).splitlines(), 1):
        line = raw.strip().rstrip(",")
        if not line:
            continue
        c = line.startswith("#")
        if colour is not None and c != colour:
            raise GridError(n, "colours and numbers are mixed", "a table holds either numbers or #rrggbb colours")
        colour = c
        if c:
            digits = re.sub(r"[#,\s\"']", "", line)
            if len(digits) % 6 or not re.fullmatch(r"[0-9a-fA-F]+", digits):
                raise GridError(n, f"'{line[:40]}' is not a row of colours", "write #7a5a40 #665544, or run together #7a5a40665544")
            rows.append(np.frombuffer(bytes.fromhex(digits), np.uint8).reshape(-1, 3) / 255.0)
        elif line[0] in "xX":
            digits = re.sub(r"\s", "", line[1:])
            if len(digits) % 2 or not digits or not re.fullmatch(r"[0-9a-fA-F]+", digits):
                raise GridError(n, f"'{line[:40]}' is not x and pairs of hex digits", "two digits per cell: x00 to xff, e.g. x337fff")
            rows.append(np.frombuffer(bytes.fromhex(digits), np.uint8).reshape(-1, 1) / 255.0)
        else:
            try:
                v = [float(w) for w in line.replace(",", " ").split()]
            except ValueError:
                raise GridError(n, f"'{line[:40]}' is not a row of numbers", "numbers with blanks between them: 0.2 0.5 0.9") from None
            if not all(np.isfinite(v)):
                raise GridError(n, "a number is not finite")
            rows.append(np.asarray(v, np.float64).reshape(-1, 1))
        if len(rows[-1]) != len(rows[0]):
            raise GridError(n, f"{len(rows[-1])} cells, but the first row has {len(rows[0])}", "every row needs the same number of cells")
    if not rows:
        raise GridError(1, "the table is empty", "e.g. 0.2 0.5 0.9")
    a = np.stack(rows)
    if max(a.shape[:2]) > MAX_CELLS:
        raise GridError(1, f"{a.shape[1]} x {a.shape[0]} cells; at most {MAX_CELLS} on a side", "it holds large areas; finer detail comes from the other nodes")
    return a, bool(colour)


def cells(text: str, kind: str) -> np.ndarray:
    """(rows, columns, 4) linear numbers: r g b value"""
    a, colour = read(text)
    if colour:
        rgb = _linear(a)
        return np.concatenate([rgb, rgb @ np.array([[0.2126], [0.7152], [0.0722]])], 2).astype(F32)
    if kind == "brightness":
        a = _linear(np.clip(a / (255.0 if not _hex(text) else 1.0), 0, 1))
    return np.repeat(np.clip(a, 0, 1), 4, axis=2).astype(F32)


def _hex(text: str) -> bool:
    return str(text).lstrip()[:1] in "xX"


def shape(text: str) -> tuple[int, int]:
    a = read(text)[0]
    return a.shape[1], a.shape[0]


def table(ctx, params) -> np.ndarray:
    return cells(params["values"], params["kind"]).reshape(-1, 4)


def _weights(t):
    t2, t3 = t * t, t * t * t
    h = F32(0.5)
    return (h * (F32(2) * t2 - t3 - t), h * (F32(3) * t3 - F32(5) * t2 + F32(2)), h * (F32(4) * t2 - F32(3) * t3 + t), h * (t3 - t2))


def by_place(ctx, inputs, params):
    w, h = ctx.size
    tab = cells(params["values"], params["kind"])
    ny, nx = tab.shape[:2]
    x = ((np.arange(w, dtype=F32) + F32(0.5)) / F32(w))[None, :] * np.ones((h, 1), F32)
    y = ((np.arange(h, dtype=F32) + F32(0.5)) / F32(h))[:, None] * np.ones((1, w), F32)
    c = [x * F32(nx), y * F32(ny)]
    if params["ragged"] > 0:
        s = rng.hash_seed(np.uint32(ctx.seed), np.uint32(params["seed"]))
        f = max(nx, ny, 3)
        for a in (0, 1):
            c[a] = (c[a] + F32(2.4) * F32(params["ragged"]) * fractal.noise(rng.hash_seed(s, np.uint32(a + 1)), x, y, f, F32(w), OCTAVES, F32(0.62))).astype(F32)
    W, I = [], []
    for a, n, size in ((0, nx, w), (1, ny, h)):
        q = (c[a] - F32(0.5)).astype(F32)
        i = np.floor(q)
        soft = max(F32(params["soft"]), F32(n) / F32(size))
        t = np.clip((q - i - F32(0.5)) / soft + F32(0.5), 0, 1).astype(F32)
        around = params["wrap"] == "both" or params["wrap"] == ("x", "y")[a]
        k = [i.astype(np.int64) + d for d in (-1, 0, 1, 2)]
        I.append([np.mod(v, n) if around else np.clip(v, 0, n - 1) for v in k])
        W.append(_weights(t))
    out = np.zeros((h, w, 4), F32)
    lo, hi = np.full((h, w, 4), F32(1e9)), np.full((h, w, 4), F32(-1e9))
    for j in range(4):
        for i in range(4):
            v = tab[I[1][j], I[0][i]]
            out = (out + (W[1][j] * W[0][i])[..., None] * v).astype(F32)
            lo, hi = np.minimum(lo, v), np.maximum(hi, v)
    out = np.clip(out, lo, hi)
    return {"value": out[..., 3], "color": np.concatenate([out[..., :3], np.ones((h, w, 1), F32)], 2)}
