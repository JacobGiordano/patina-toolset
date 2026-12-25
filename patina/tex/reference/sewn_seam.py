"""numpy reference for sewn_seam (patina/tex/wgsl/pattern/sewn_seam.wgsl): cloth or leather sewn together along straight seams.

``count`` seams per tile, side by side; everything is measured from the nearest one: s runs along it (0..1), d across (texels, the lower or
right cloth has d > 0), both with a little wander. Four constructions (``KINDS``), hw = half the width:

- lap: the lower end of one cloth lies on the next one: a soft step up at -hw, where the edge of the next one lies underneath, a second one
  in the middle, where the hem turned under ends, and a sharp one down at hw.
- felled: both edges are tucked in: a flat band with two sharp sides (jeans, tents).
- piping: a round cord between two cloths that dive down beside it (upholstery, bags).
- butt: the cloths meet edge to edge and roll down into a groove.

Rows of stitches lie on it, or beside the cord. A stitch is a short piece of twisted thread at a slight slant that dives into the cloth at
both ends; tight ones (``pucker``) draw the cloth in along the row and gather it into short waves across the seam.
height: 0.4 = the cloth beside the seam; one thickness of cloth is 0.3, a thread 0.25.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise, perlin, smooth

F32, U32 = np.float32, np.uint32
KINDS = ("lap", "felled", "piping", "butt")
CLOTH = F32(0.4)


def _f(a):
    return np.asarray(a, F32)


def _ss(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), F32(0), F32(1)).astype(F32)
    return (t * t * (F32(3) - F32(2) * t)).astype(F32)


def _bell(x):
    return np.exp(-(x * x)).astype(F32)


def _line(d, w):
    """A line of half width w at distance d: thinner than a texel it gets fainter, not wider."""
    wide = np.maximum(w, F32(0.7))
    return _f(w / wide * _bell(d / wide))


def sewn_seam(ctx, inputs, p):
    w, h = ctx.size
    one, half = F32(1), F32(0.5)
    u, v = np.meshgrid(((np.arange(w, dtype=F32) + half) / F32(w)).astype(F32), ((np.arange(h, dtype=F32) + half) / F32(h)).astype(F32))
    down = p["direction"] == "down"
    s, y, L, A = (v, u, F32(h), F32(w)) if down else (u, v, F32(w), F32(h))           # along, across, and their texels
    seed, m, rough, pucker = rng.hash_seed(ctx.seed, p["seed"]), int(p["count"]), F32(p["rough"]), F32(p["pucker"])
    kind, rows = KINDS.index(p["kind"]), int(p["rows"])
    q = _f((y - F32(p["at"])) * F32(m))
    k = np.floor(q + half)
    d0 = _f((q - k) / F32(m) * A)
    num = np.mod(k.astype(np.int64), m)
    key = rng.hash2(seed, num.astype(U32), U32(1))

    def line(stream, f, octaves, gain):
        return noise(rng.hash_seed(key, stream), s, F32(0.37), max(int(f), 1), L, octaves, gain)

    hw0, tr = F32(F32(p["width"]) * half), F32(F32(p["thread"]) * half)
    d = _f(d0 - rough * hw0 * F32(0.9) * line(1, 3, 5, 0.5))
    hw = _f(hw0 * (one + rough * F32(0.35) * line(2, 5, 4, 0.6)))
    side = np.abs(d)
    fray = _f(rough * F32(0.10) * hw0 * line(3, F32(1.5) * L / hw0, 5, 0.6))                   # no edge is a ruled line
    soft = max(F32(0.10) * hw0, one)
    away = F32(0.5) * A / F32(m)
    window = _ss(away, F32(0.8) * away, np.abs(d0))
    cut, fine = _f(hw + fray), _f(F32(0.12) * hw)
    if kind == 0:
        band = _f((F32(0.7) * _ss(F32(-1.4) * hw, F32(-0.8) * hw, d) + F32(0.3) * _ss(F32(-0.2) * hw, F32(0.02) * hw, _f(d + fray))) * _ss(cut + soft, cut - soft, d))
        crease = _line(d - cut, fine)
    elif kind == 1:
        band = _f(_ss(-cut - F32(2) * soft, -cut + soft, d) * _ss(cut + soft, cut - soft, d))
        crease = np.maximum(_line(d - cut, fine), F32(0.6) * _line(d + cut, fine))
    elif kind == 2:
        band = _f(np.sqrt(np.clip(one - d * d / (hw * hw), F32(0), one)))
        crease = _line(side - hw, _f(F32(0.18) * hw))
    else:
        band = np.zeros(d.shape, F32)
        crease = _line(d - fray, fine)
    z = _f(CLOTH + F32(0.36 if kind == 0 else 0.3) * band)
    if kind == 2:                                                                       # the cloth dives down beside the cord
        z = _f(CLOTH + F32(0.45) * band - F32(0.25) * _bell((side - hw) / (F32(0.45) * hw)) * (one - band))
    if kind == 3:
        z = _f(CLOTH - F32(0.35) * _bell(d / (F32(0.45) * hw)))
    # the thread gathers the cloth
    n = max(int(np.rint(L / F32(p["stitch"]))), 1)
    if rows > 0:
        lie = _f(line(4, max(n // 7, 1), 3, 0.6) + F32(0.6) * line(5, max(n // 3, 1), 2, 0.5) * _bell(d / (F32(1.3) * hw)))
        z = _f(z + F32(1.1) * pucker * lie * np.exp(-np.maximum(side - F32(0.6) * hw, F32(0)) / (F32(1.4) * hw)) * window)
    thread, holes, top = np.zeros(d.shape, F32), np.zeros(d.shape, F32), np.zeros(d.shape, F32)
    pull = np.zeros(d.shape, F32)
    thick = max(tr, F32(0.6))
    shown = np.clip(tr / F32(1.5) - one, F32(0), one)                                    # plies and fibres of threads wide enough
    tufts = max(int(np.rint(F32(1.6) * F32(p["stitch"]) / F32(p["thread"]))), 1)
    for j in range(rows):
        place = F32((j - (rows - 1) / 2) * 1.3 / max(rows - 1, 1))
        if kind == 2:
            place = F32((1.5 if j % 2 == 0 else -1.5) * (1 + 0.45 * (j // 2)))
        rk = rng.hash2(key, U32(j), U32(2))
        x = _f(d - place * hw - rough * F32(0.14) * hw0 * noise(rng.hash_seed(rk, 6), s, F32(0.37), 8, L, 4, 0.5))
        t = _f(s * F32(n) + rng.u01(rk))
        i = np.floor(t)
        f = _f(t - i)
        hk = rng.hash2(rk, np.mod(i.astype(np.int64), n).astype(U32), U32(3))
        r = [rng.u01(rng.hash2(hk, U32(a), U32(0))).astype(F32) for a in range(1, 4)]
        reach = F32(0.43) - rough * F32(0.07) * r[0]                                     # half the stitch, of the step
        a = _f((f - half - rough * F32(0.06) * (r[1] - half)) / reach)
        lean = F32(0.16) + rough * F32(0.30) * (r[2] - half)
        # it narrows where it dives into the cloth; loose fibres blur its outline
        slim = F32(0.62) + F32(0.38) * _ss(one, half, np.abs(a))
        wool = shown * perlin(rng.hash2(rk, U32(8), U32(0)), _f(t * F32(tufts)), _f(F32(0.7) * x / thick), (n * tufts, 64))
        b = _f((x - lean * (f - half) * F32(p["stitch"])) / (thick * slim) * (one + F32(0.45) * wool))
        mid = _f((i + half - rng.u01(rk)) / F32(n))
        gone = F32(1.4) * F32(p["worn"]) * np.clip(half + F32(2.2) * noise(rng.hash_seed(rk, 7), _f(mid - np.floor(mid)), F32(0.37), 9, L, 3, 0.6), 0, 1)
        there = np.where(rng.u01(rng.hash2(hk, U32(4), U32(0))) < gone, F32(0), one)      # torn out: the holes stay
        body = _f(np.sqrt(np.clip(one - b * b, F32(0), one)) * min(tr / F32(0.6), one) * _ss(one, F32(0.80), np.abs(a)) * there)
        # two plies, laid round each other
        turn = _f(f * F32(p["stitch"]) / (F32(1.9) * F32(p["thread"])) + F32(0.32) * np.arcsin(np.clip(b, -one, one)) + r[0])
        e = _f(F32(2) * (turn - np.floor(turn)) - one)
        strand = perlin(rng.hash2(hk, U32(5), U32(0)), _f(F32(5) * turn), _f(F32(0.35) * f * F32(p["stitch"]) / thick), (4096, 64))
        ply = one - shown * (F32(0.42) * (one - np.sqrt(np.maximum(one - e * e, F32(0)))) + F32(0.35) * np.maximum(-strand, F32(0)))
        rise = _f(body * ply * (one - F32(0.75) * a * a * np.abs(a)))
        near = _f(np.minimum(f, one - f) * F32(p["stitch"]))
        hole = _f(_bell(near / (F32(0.9) * thick)) * _bell(x / (F32(0.9) * thick)) * min(tr / F32(0.6), one))
        thread, top = np.maximum(thread, smooth(0.0, 0.5, body)), np.maximum(top, rise)
        holes = np.maximum(holes, hole)
        pull = np.maximum(pull, _bell(x / (F32(1.6) * tr + F32(0.16) * hw)) * (F32(0.45) + F32(0.55) * there * (one - F32(0.7) * np.abs(F32(2) * f - one))))
    z = _f(z - F32(0.16) * (F32(0.3) + F32(0.7) * pucker) * pull - F32(0.12) * holes * (one - thread))
    z = _f(z + F32(0.25) * top)
    above = np.where(d > (cut if kind < 2 else F32(0)), 1, 0)
    return {"height": np.clip(z, 0, 1).astype(F32), "thread": thread, "band": np.clip(band, 0, 1).astype(F32),
            "line": np.clip(np.maximum(crease, holes) * (one - thread), 0, 1).astype(F32), "id": (1 + np.mod(num + above, m)).astype(np.uint32)}
