"""numpy reference for planks (patina/tex/wgsl/pattern/planks.wgsl).

Layout, for horizontal boards (direction "y" is the same with x and y swapped; count is (boards per
row, rows) here):

- Rows: cy per tile. With width_var 0 the row borders sit at (j + 0.5) / cy, as in tiles. With
  width_var w, border k moves by (h_k - 0.5) w slots (h_k hashed from the wrapped k), so rows are
  1 - w to 1 + w slots wide and still fill the tile exactly.
- End joints: cx boards per row; board k ends at k + 0.5 + (h - 0.5) x length_var (slot units), so
  boards are 1 - length_var to 1 + length_var slots long. stagger moves row j's joints on by
  frac(j x stagger) boards (in whole 1/1024 boards, so positions stay exact in f32).
- joints=False: one endless board per row; it runs over the tile border, and uv along it is the
  plain position along the tile (it jumps where the texture repeats).

Distances are in texels (gap and bevel arrive in texels). The bevel profile is smoothstep(0, bevel,
distance inside the gap), as in tiles; bevel is at least one texel and at most what fits in the
narrowest possible board. gap is the share of the texel that lies within gap / 2 of a border.

wear (k = 2 x wear; 0 = the exact boards above). A board only ever loses wood, so borders, ids and uv stay where they are.
loss = k x 1.2 % of a row's height, in texels:

- each side draws back by loss x max(0.35 + 1.6 n, 0), n its own noise along the board, 5 bends per tile and finer down to
  the texel; each end by a noise across the board (frayed fibres) plus a cut that is not quite square;
- slivers: long thin splinters gone from the arris, a noise stretched 14 times along the board, only near an edge;
- the bevel is blunt here and crisp there;
- the face is cupped (up or down), twisted and uneven: up to k x 28 % of the height, always downwards.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise, smooth

F32 = np.float32
STAGGER_STEPS = 1024


def stagger_step(stagger: float) -> int:
    """stagger in whole 1/1024 boards, 0..1023."""
    return int(round(float(stagger) * STAGGER_STEPS)) % STAGGER_STEPS


def _uv(n):
    return ((np.arange(n, dtype=F32) + F32(0.5)) / F32(n)).astype(F32)


def _find_slot(x, n, s, row, spread):
    """(slot, distance to its lower border, to its upper border, size), in slot units."""
    one, half = F32(1.0), F32(0.5)
    k0 = np.floor(x).astype(np.int64)
    c0 = (x - (k0.astype(F32) + half)).astype(F32)       # exact

    def off(k):
        hh = rng.u01(rng.hash2(s, np.mod(k, n).astype(np.uint32), row))
        return ((hh - half) * F32(spread)).astype(F32)

    e0, e1, em = off(k0), off(k0 + 1), off(k0 - 1)
    up = c0 >= e0
    i = np.mod(np.where(up, k0 + 1, k0), n)
    lo = np.where(up, c0 - e0, (c0 + one).astype(F32) - em).astype(F32)
    hi = np.where(up, (one - c0).astype(F32) + e1, e0 - c0).astype(F32)
    span = np.where(up, one + (e1 - e0).astype(F32), one + (e0 - em).astype(F32)).astype(F32)
    return i, lo, hi, span


def _rows_of_boards(ctx, count, p):
    """Horizontal boards; count = (boards per row, rows)."""
    w, h = ctx.size
    cx, cy = int(count[0]), int(count[1])
    one, half, zero = F32(1.0), F32(0.5), F32(0.0)
    s = rng.hash_seed(ctx.seed, p["seed"])
    u = np.broadcast_to(_uv(w)[None, :], (h, w))
    v = np.broadcast_to(_uv(h)[:, None], (h, w))
    sw, sh = F32(F32(w) / F32(cx)), F32(F32(h) / F32(cy))
    lv, wv = F32(p["length_var"]), F32(p["width_var"])
    ends = None

    if wv > 0:
        j, lo, hi, span = _find_slot((v * F32(cy)).astype(F32), cy, rng.hash_seed(s, 5), np.uint32(0), wv)
        fy = (lo / span).astype(F32)
        dy = (np.minimum(lo, hi) * sh).astype(F32)
        sides = (lo * sh).astype(F32), (hi * sh).astype(F32)
    else:
        yr = (v * F32(cy) + half).astype(F32)
        jr = np.floor(yr)
        fy = (yr - jr).astype(F32)
        j = np.mod(jr.astype(np.int64), cy)
        dy = (np.minimum(fy, one - fy) * sh).astype(F32)
        sides = (fy * sh).astype(F32), ((one - fy) * sh).astype(F32)

    if p["joints"]:
        shift = ((j * stagger_step(p["stagger"])) % STAGGER_STEPS).astype(F32) / F32(STAGGER_STEPS)
        i, lo, hi, span = _find_slot((u * F32(cx) - shift).astype(F32), cx, rng.hash_seed(s, 1),
                                     j.astype(np.uint32), lv)
        fx = (lo / span).astype(F32)
        d = np.minimum((np.minimum(lo, hi) * sw).astype(F32), dy).astype(F32)
        hm = F32(half * min(F32((one - lv) * sw), F32((one - wv) * sh)))
        ends = (lo * sw).astype(F32), (hi * sw).astype(F32)
    else:
        i, fx, d = np.zeros_like(j), u.astype(F32), dy
        hm = F32(F32(half * (one - wv)) * sh)

    g = F32(half * F32(p["gap"]))
    kw = F32(F32(2.0) * F32(p["wear"]))
    face, bevel = zero, F32(p["bevel"])
    if kw > 0:
        W, u01 = F32(w), rng.u01
        key = rng.hash2(rng.hash_seed(s, 9), i.astype(np.uint32), j.astype(np.uint32))
        across = np.full(u.shape, F32(0.37), F32)

        def num(n):
            return u01(rng.hash2(key, np.uint32(n), np.uint32(0))).astype(F32)

        loss = F32(kw * F32(0.012) * sh)
        fc = min(max(cy * 9, 8), 256)
        sliver = smooth(0.07, 0.2, noise(rng.hash_seed(key, 1), u, v, (max(fc // 14, 1), fc), W, 6, 0.6))
        side = [(q - loss * np.maximum(F32(0.35) + F32(1.6) * noise(rng.hash_seed(key, 2 + m), u, across, 5, W, 9, 0.6), zero)).astype(F32)
                for m, q in enumerate(sides)]
        near = d
        d = np.minimum(*side)
        if ends is not None:
            for m, q in enumerate(ends):
                skew = (fy - half) * F32(2.0) * (num(6 + m) - half)
                cut = F32(0.5) + F32(1.4) * noise(rng.hash_seed(key, 4 + m), across, v, 2 * fc, W, 7, 0.75) + skew
                d = np.minimum(d, q - loss * np.maximum(cut, zero)).astype(F32)
        d = (d - F32(2.2) * loss * sliver * (one - smooth(0.0, F32(9.0) * loss + one, near))).astype(F32)
        blunt = noise(rng.hash_seed(key, 8), u, v, (max(fc // 9, 1), max(fc // 6, 1)), W, 5, 0.6)
        bevel = (np.maximum(bevel * (one + F32(2.4) * min(kw, one) * blunt), F32(0.3) * bevel) + half * loss * (half + blunt)).astype(F32)
        x = (F32(2.0) * fy - one).astype(F32)
        cup, twist = F32(2.0) * num(9) - one, F32(2.0) * num(10) - one
        face = (kw * (F32(0.10) * np.abs(cup) * np.where(cup > zero, x * x, one - x * x)
                      + F32(0.04) * (one + twist * x * np.sin(F32(6.2831853) * (u + num(11))))
                      + F32(0.10) * (half + noise(rng.hash_seed(key, 12), u, v, (3, max(2 * cy, 3)), W, 4, 0.5)))).astype(F32)
    din = (d - g).astype(F32)
    be = np.maximum(np.minimum(np.maximum(bevel, one), F32(hm - g)), F32(1e-4)).astype(F32)
    t = np.clip(din / be, zero, one).astype(F32)
    prof = (t * t * (F32(3.0) - F32(2.0) * t)).astype(F32)
    top = (one - F32(p["height_var"]) * rng.u01(rng.hash2(s, i.astype(np.uint32), j.astype(np.uint32)))).astype(F32)
    gap = np.clip(np.minimum(g, d + half) - np.maximum(-g, d - half), zero, one).astype(F32)
    if kw > 0:
        gap = np.clip(g + half - d, zero, one).astype(F32)
    return {"height": (prof * top * (one - face)).astype(F32), "id": (1 + j * cx + i).astype(np.uint32),
            "edge": (one - prof).astype(F32), "gap": gap, "uv": np.stack([fx, fy], axis=-1).astype(F32),
            "parity": ((i + j) % 2).astype(F32)}


def planks(ctx, inputs, p):
    if p["direction"] == "x":
        return _rows_of_boards(ctx, p["count"], p)
    # standing boards: the same layout of the transposed (square) tile, transposed back
    nx, ny = int(p["count"][0]), int(p["count"][1])
    o = _rows_of_boards(ctx, (ny, nx), p)
    idt = o["id"].T.astype(np.int64) - 1          # column * ny + board in the transposed grid
    out = {k: np.ascontiguousarray(o[k].T) for k in ("height", "edge", "gap", "parity")}
    out["id"] = (1 + (idt % ny) * nx + idt // ny).astype(np.uint32)
    out["uv"] = np.ascontiguousarray(o["uv"].transpose(1, 0, 2)[..., ::-1])
    return out


def planks_ranges(params):
    return {k: (0.0, 1.0) for k in ("height", "edge", "gap", "uv", "parity")}
