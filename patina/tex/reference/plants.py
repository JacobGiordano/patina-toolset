"""numpy reference for plants (patina/tex/wgsl/pattern/plants.wgsl): small plants seen from above, grown, not stamped.

1. ``grow`` (host, shared with the node) grows every plant from its root out of curved parts, each a quadratic curve with a
   width and a height along it. creeper: stems that wander over the ground, most of them to one side, and branch twice, a pair of
   small leaves at every joint. grass: a tuft of several shoots, each a few blades, bent the way the wind and the neighbours bend
   it; some blades are folded over, the dead ones lie at the bottom. rosette: broad leaves in a circle, the young ones on top.
   litter: dead needles, stalks and bits of leaf, lying as they fell. Lengths are fractions of the tile, so the plants are the
   same at every render size.
2. ``build_table`` sorts the parts into a grid of cells, so a texel looks only at the parts near it.
3. Each texel finds the nearest point of each part's curve, its place across it, and its height there; the highest part shows.
   Edges are soft over one texel, and a blade thinner than a texel covers it in part.

A height map cannot hold the air under a blade: at its true height every blade would be a wall down to the ground. So the true
height only decides what lies on top; what comes out is pressed flat (``pressed``): low parts keep half their height, the highest end
near three times the width of a leaf. The profile across a blade keeps its slope. Heights are in units of ``size``.
"""

from __future__ import annotations

import functools

import numpy as np

from patina.tex.reference import rng

F32, U32 = np.float32, np.uint32
HABITS = ("grass", "creeper", "rosette", "litter")
STEM, BLADE, LEAF, FOOT = 0, 1, 2, 3                # FOOT: the lower piece of a folded blade, as wide at its end
LIMIT, BATCH, JOINTS = 400_000, 64, 32          # parts per tile; plants grown at a time; joints of the longest stem
COLS = 24                                       # p0.xy q1.xy | q2.xy half-width kind | z0 z1 z2 roll | fold id plant tip0 | root.xy keep tip1 | dry0 dry1 - -


class _Dice:
    """Uniform random arrays from the node's stream: a new key for every draw, one value per index."""

    def __init__(self, seed):
        self.seed, self.k = seed, 0

    def __call__(self, *index):
        self.k += 1
        h = rng.hash_seed(self.seed, U32(self.k))
        for i in index:
            h = rng.hash2(h, np.asarray(i).astype(U32), U32(77))
        return rng.u01(h).astype(np.float64)


def _parts(p0, q1, q2, w, kind, z, roll, fold, plant, tip0, tip1, dry0=0, dry1=0):
    out = np.zeros((len(p0), COLS))
    out[:, 0:2], out[:, 2:4], out[:, 4:6], out[:, 6], out[:, 7] = p0, q1, q2, w, kind
    out[:, 8:11] = np.stack(np.broadcast_arrays(*z), -1)
    out[:, 11], out[:, 12], out[:, 14], out[:, 15], out[:, 19], out[:, 20], out[:, 21] = roll, fold, plant, tip0, tip1, dry0, dry1
    return out


def _vec(a, r):
    return np.stack([np.cos(a) * r, np.sin(a) * r], -1)


def _lie(a, way, lean):
    """Directions turned towards one way (radians, image rows run down) by lean: 0 = as they were, 1 = all of them that way."""
    if lean <= 0:
        return a
    return way + (np.mod(a - way + np.pi, 2 * np.pi) - np.pi) * (1 - lean)


def _creeper(u, plant, root, reach, size, leaf, fullness, upright, leaves, dead, way=0.0, lean=0.0):
    parts, n = [], int(round(6 + 8 * fullness))
    who = np.repeat(np.arange(len(plant)), n)
    j = np.tile(np.arange(n), len(plant))
    key = plant[who] * 64 + j
    some = np.nonzero(u(key) < (0.35 + 0.65 * u(plant))[who])[0]                                           # few stems here, many there
    who, j, key = who[some], j[some], key[some]
    side = 2 * u(key) - 1                                                                                   # it creeps to where the light is
    away = np.pi * side * (0.30 + 0.70 * np.abs(side))
    angle = _lie(7 * u(plant)[who] + away, way, lean)
    length = reach[who] * (0.18 + 0.82 * u(key)) * (0.30 + 0.70 * (0.5 + 0.5 * np.cos(away)) ** 1.5)
    start = root[who] + _vec(2 * np.pi * u(key), 1.3 * leaf * np.sqrt(u(key)))                              # a crown, not a point
    tip0, z0 = np.zeros(len(key)), 0.10 * leaf / size * np.ones(len(key))
    for level in range(3):
        k = np.clip(np.round(length / (0.80 * leaf)), 2, JOINTS).astype(int)
        step, m = length / k, int(k.max())
        c = np.arange(m)[None]
        turn = 0.30 * (u(key)[:, None] - 0.5) + 0.42 * (u(key[:, None], c) - 0.5)
        a = angle[:, None] + np.cumsum(turn, 1)
        pos = np.concatenate([np.zeros((len(k), 1, 2)), np.cumsum(_vec(a, step[:, None]), 1)], 1)          # joints 0..k
        lie = z0[:, None] + leaf / size * (0.35 + 0.5 * upright) * u(key[:, None], np.arange(m + 1)[None])     # they lie over each other
        age = tip0[:, None] + (1 - tip0[:, None]) * np.arange(m + 1)[None] / k[:, None]                   # 0 at the root, 1 at the end
        # the stem: from the middle of one joint to the middle of the next, through the joint, so it never has a corner
        s, i = np.nonzero(np.arange(m)[None] < k[:, None])
        a0 = np.where((i == 0)[:, None], pos[s, 0], 0.5 * (pos[s, i] + pos[s, np.maximum(i - 1, 0)]))
        a1, a2 = pos[s, i], np.where((i == k[s] - 1)[:, None], pos[s, i + 1], 0.5 * (pos[s, i] + pos[s, i + 1]))
        thick = leaf * 0.085 * (1.25 - 0.8 * age[s, i]) * (1 - 0.2 * level)
        parts.append(_parts(start[s] + a0, a1 - a0, a2 - a0, thick, STEM, (lie[s, np.maximum(i - 1, 0)], lie[s, i], lie[s, i]), 0, thick / size,
                            plant[who[s]], age[s, i], age[s, i + 1], (1 - age[s, i]) * 0.6, (1 - age[s, i + 1]) * 0.6))
        # a pair of leaves at every joint, small at the end, gone near the root
        s, i = np.nonzero((np.arange(m + 1)[None] >= 1) & (np.arange(m + 1)[None] <= k[:, None]))
        s, i = np.repeat(s, 2), np.repeat(i, 2)
        side = np.tile([-1.0, 1.0], len(s) // 2)
        kk = key[s] * 4096 + i * 2 + (side > 0)
        there = u(kk) < leaves * np.clip(0.55 + 3 * age[s, i], 0, 1)
        s, i, side, kk = s[there], i[there], side[there], kk[there]
        out = a[s, np.minimum(i, k[s] - 1)] + side * np.radians(42 + 42 * u(kk))
        long = leaf * (0.62 + 0.38 * u(kk)) * (1 - 0.45 * age[s, i] ** 4)
        bend = side * long * 0.16 * (u(kk) - 0.3)
        q2 = _vec(out, long)
        q1 = 0.5 * q2 + _vec(out + np.pi / 2, bend)
        up, unit = lie[s, i] + leaf / size * (0.15 + 0.55 * u(kk)), leaf / size
        slope = (0.75 * upright + 0.55) * (u(kk) - 0.35)
        parts.append(_parts(start[s] + pos[s, i], q1, q2, long * (0.29 + 0.09 * u(kk)), LEAF,
                            (lie[s, i], up, up + unit * slope), unit * 0.30 * (u(kk) - 0.5), unit * (0.14 * u(kk) - 0.03), plant[who[s]], age[s, i], age[s, i],
                            *(2 * [(u(kk) < 0.8 * dead * (1 - age[s, i])).astype(float)])))
        if level == 2:
            break
        s, i = np.nonzero((np.arange(m)[None] >= 1) & (np.arange(m)[None] < k[:, None] - 2))              # side stems
        kk = key[s] * 4096 + i
        grown = u(kk) < (0.22 + 0.30 * fullness) * (1 - 0.35 * level)
        s, i, kk = s[grown], i[grown], kk[grown]
        if not len(s):
            break
        start, angle = start[s] + pos[s, i], a[s, i] + np.where(u(kk) < 0.5, -1, 1) * np.radians(28 + 30 * u(kk))
        length, tip0, z0 = (k[s] - i) * step[s] * (0.35 + 0.45 * u(kk)), age[s, i], lie[s, i]
        who, key = who[s], kk % (1 << 31)
    return np.concatenate(parts)


def _grass(u, plant, root, reach, size, leaf, fullness, upright, leaves, dead, way=0.0, lean=0.0):
    n = int(round(24 + 140 * fullness))
    who, j = np.repeat(np.arange(len(plant)), n), np.tile(np.arange(n), len(plant))
    key = plant[who] * 512 + j
    share = (0.30 + 0.70 * u(plant)) * np.clip(reach / size, 0.3, 1)                                      # a small tuft has fewer blades
    some = np.nonzero((j < share[who] * n) & (u(key) < leaves))[0]
    who, j, key = who[some], j[some], key[some]
    wind = 2 * np.pi * (_wave(u, root) + 0.35 * (u(plant) - 0.5))                                          # neighbours are bent the same way
    firm = 0.25 + 0.75 * u(plant)                                                                           # how much this tuft gives in to it
    shoot = plant[who] * 512 + 256 + j % np.maximum(1 + (share[who] * n / 6).astype(int), 2)              # a few blades to a shoot
    at = _vec(2 * np.pi * u(shoot), 0.22 * reach[who] * np.sqrt(u(shoot)))
    side = 2 * u(shoot) - 1
    a = wind[who] + np.pi * side * (1 - 0.72 * firm[who] * (1 - 0.6 * np.abs(side))) + 1.1 * (u(key) - 0.5)
    dry = u(key) < dead * (0.5 + u(plant))[who]
    long = reach[who] * (0.25 + 0.75 * u(key) ** 1.2) * (0.80 + 0.20 * np.cos(a - wind[who]))
    a = _lie(a, way, lean)
    up = np.clip(upright + 0.5 * (u(key) - 0.5), 0, 1) * np.where(dry, 0.25, 1)
    flat, rise = long * (1 - 0.7 * up), long / size
    w = 0.5 * leaf * (0.45 + 0.55 * u(key)) * np.where(dry, 0.8, 1)
    roll, fold = leaf / size * 0.7 * (u(key) - 0.5), leaf / size * 0.35 * u(key)
    sway = flat * 0.5 * (u(key) + u(key) - 1)
    q2 = _vec(a, flat)
    q1 = _vec(a, flat * (0.40 + 0.25 * u(key))) + _vec(a + np.pi / 2, sway)
    top = rise * (0.25 + 0.75 * up) * np.where(dry, 0.4, 1)
    z0, z2 = 0.02 * u(key), top * (0.15 + 0.75 * up * u(key))
    pale = u(key) ** 3 * 0.8                                                                                 # living blades dry from the tip
    d0, d1 = np.where(dry, 0.75 + 0.25 * u(key), 0), np.where(dry, 1, pale)
    p0, ident = root[who] + at, plant[who]
    bent = u(key) < np.where(dry, 0.45, 0.12)                                                               # folded over: two parts
    cut, turn = 0.35 + 0.4 * u(key), np.where(u(key) < 0.5, -1, 1) * (0.5 + 1.4 * u(key))
    whole = _parts(p0, q1, q2, w, BLADE, (z0, top, z2), roll, fold, ident, 0, 1, d0, d1)[~bent]
    knee = 2 * (cut * (1 - cut))[:, None] * q1 + (cut * cut)[:, None] * q2                                  # the curve up to there
    zk = 2 * cut * (1 - cut) * top + cut * cut * z2
    lower = _parts(p0, cut[:, None] * q1, knee, w, FOOT, (z0, cut * top, zk), roll, fold, ident, 0, cut, d0, d0 + cut * (d1 - d0))[bent]
    rest = _vec(a + turn, flat * (1 - cut) * 0.9)
    upper = _parts(p0 + knee, 0.5 * rest + _vec(a + turn + np.pi / 2, 0.15 * flat * (u(key) - 0.5)), rest, 0.95 * w, BLADE,
                   (zk, zk * 0.8, 0.4 * zk), -roll, fold, ident, cut, 1, d0 + cut * (d1 - d0), np.maximum(d1, 0.5))[bent]
    return np.concatenate([whole, lower, upper])


def _wave(u, root):
    """A slow, random number per place (0..1 and beyond), the same over the tile's border."""
    x, k = 2 * np.pi * root, np.arange(3)
    a = u(k + 9000)[None] + u(k + 9100)[None] * np.sin(x[:, :1] * np.array([1, 0, 1]) + x[:, 1:] * np.array([0, 1, -1]) + 7 * u(k + 9200)[None])
    return a.sum(1)


def _rosette(u, plant, root, reach, size, leaf, fullness, upright, leaves, dead, way=0.0, lean=0.0):
    n = int(round(6 + 12 * fullness))
    who, j = np.repeat(np.arange(len(plant)), n), np.tile(np.arange(n), len(plant))
    key = plant[who] * 64 + j
    young = (j + 0.5) / n                                                                              # the young ones are short and lie on top
    a = j * np.radians(137.5) + 7 * u(plant)[who] + 0.5 * (u(key) - 0.5)
    long = reach[who] * (1 - 0.65 * young) * (0.8 + 0.2 * u(key))
    up = np.clip(0.15 + 0.55 * upright + 0.35 * young, 0, 1)
    q2 = _vec(a, long * (1 - 0.35 * up))
    q1 = 0.5 * q2 + _vec(a + np.pi / 2, long * 0.3 * (u(key) - 0.5))
    w = 0.5 * leaf * (1 - 0.45 * young) * (0.8 + 0.2 * u(key))
    top = 0.25 * young + long / size * 0.35 * up + 0.02
    keep = u(key) < leaves
    dry = np.where(u(key) < 1.6 * dead * (1 - young), 1, 0.5 * dead * u(key) * (1 - young))                 # the outer ones die first
    return _parts(root[who], q1, q2, w, LEAF, (0.12 * young, top, 0.18 * young + long / size * (0.45 * up - 0.12) * u(key)),
                  leaf / size * 0.5 * (u(key) - 0.5), leaf / size * (0.05 + 0.25 * u(key)), plant[who], 0, 1, 0.6 * dry, dry)[keep]


def _litter(u, plant, root, reach, size, leaf, fullness, upright, leaves, dead, way=0.0, lean=0.0):
    n = int(round(3 + 14 * fullness))
    who, j = np.repeat(np.arange(len(plant)), n), np.tile(np.arange(n), len(plant))
    key = plant[who] * 64 + j
    p0 = root[who] + _vec(2 * np.pi * u(key), reach[who] * u(key) ** 0.7)                                   # denser in the middle: it gathers
    what, a = u(key), _lie(2 * np.pi * u(key), way, lean)
    kind = np.where(what < 0.5, STEM, np.where(what < 0.8, BLADE, LEAF))
    keep = (kind == STEM) | (u(key) < leaves)
    long = leaf * np.where(kind == STEM, 4 + 16 * u(key) ** 2, np.where(kind == BLADE, 4 + 10 * u(key), 1.2 + 1.3 * u(key)))
    q2 = _vec(a, long)
    q1 = 0.5 * q2 + _vec(a + np.pi / 2, long * np.where(kind == STEM, 0.10, 0.5) * (u(key) - 0.5))
    w = leaf * np.where(kind == STEM, 0.10 + 0.14 * u(key), np.where(kind == BLADE, 0.25 + 0.2 * u(key), 0.35 + 0.2 * u(key)))
    unit = leaf / size
    lie = unit * 1.2 * u(key)
    z = (lie, lie + unit * 0.5 * u(key), lie + unit * (0.2 + 1.0 * upright) * u(key))
    fold = np.where(kind == STEM, w / size, unit * 0.3 * (u(key) - 0.3))
    old = 0.6 + 0.4 * u(key)
    return _parts(p0, q1, q2, w, kind, z, unit * 0.5 * (u(key) - 0.5), fold, plant[who], 0, 1, old, old)[keep]


@functools.lru_cache(maxsize=8)
def grow(seed: int, habit: str, count: int, size: float, scale: tuple, leaf: float, fullness: float, upright: float, leaves: float, dead: float,
         angle: float = 270.0, lean: float = 0.0):
    """(parts float32 (n, COLS), plants grown). Lengths in tile widths. Plants past LIMIT parts are left out (the node warns)."""
    make = {"grass": _grass, "creeper": _creeper, "rosette": _rosette, "litter": _litter}[habit]
    out, total, done = [], 0, 0
    base = _Dice(U32(seed))
    i = np.arange(count)
    root, reach, keep = np.stack([base(i), base(i)], -1), size * (scale[0] + (scale[1] - scale[0]) * base(i)), base(i)
    while done < count and total < LIMIT:
        q = i[done: done + BATCH]
        part = make(_Dice(rng.hash_seed(U32(seed), U32(5000))), q, root[q], reach[q], size, leaf, fullness, upright, leaves, dead,
                    -np.radians(angle), lean)
        w = part[:, 14].astype(int)
        part[:, 16:18], part[:, 18] = root[w], keep[w]
        out.append(part)
        total, done = total + len(part), done + len(q)
    parts = np.concatenate(out) if out else np.zeros((0, COLS))
    parts[:, 0:2] -= np.floor(parts[:, 0:2])
    parts[:, 13], parts[:, 14] = np.arange(len(parts)) + 1, parts[:, 14] + 1                                # ids: 0 = no plant
    parts = parts.astype(F32)
    parts.setflags(write=False)
    return parts, done


def grown(ctx, p):
    w = float(ctx.size[0])
    r = lambda x, n=7: round(float(x), n)                                       # noqa: E731
    lo, hi = (float(v) for v in p["scale"])
    return grow(int(rng.hash_seed(ctx.seed, p["seed"])), p["habit"] if isinstance(p["habit"], str) else HABITS[int(p["habit"])], int(p["count"]),
                r(p["size"] / w), (r(min(lo, hi)), r(max(lo, hi))), r(p["leaf"] / w), r(p["fullness"]), r(p["upright"]), r(p["leaves"]), r(p["dead"]),
                r(p["angle"]), r(p["lean"]))


def _box(parts, texel):
    """Bounding boxes (lo xy, hi xy), tile widths: the hull of the curve's three points, its width and the soft edge."""
    p0, w = parts[:, 0:2].astype(np.float64), parts[:, 6:7].astype(np.float64) + 0.5 * texel + 1e-5
    pts = np.stack([p0, p0 + parts[:, 2:4], p0 + parts[:, 4:6]])
    return pts.min(0) - w, pts.max(0) + w


def _spread(first, n):
    """Index pairs of all cells in boxes: first (m, 2), n (m, 2) -> which box, x, y."""
    size = n[:, 0] * n[:, 1]
    who = np.repeat(np.arange(len(n)), size)
    at = np.arange(size.sum()) - np.repeat(np.cumsum(size) - size, size)
    return who, first[who, 0] + at % n[who, 0], first[who, 1] + at // n[who, 0]


def build_table(parts, leaf, texel):
    """(table float32 (rows, 4), cells per side, first row of the list, first row of the parts). Rows: (start, length) of the list
    of each cell, two cells a row; the lists, four a row; the parts, six rows each. texel: of the render, tile widths."""
    g = int(np.clip(1.0 / max(1.5 * leaf, 1e-6), 2, 256)) // 2 * 2
    lo, hi = _box(parts, texel)
    a, b = np.floor(lo * g).astype(np.int64), np.floor(hi * g).astype(np.int64)
    who, x, y = _spread(a, np.minimum(b - a + 1, g))
    cell = (y % g) * g + x % g
    order = np.argsort(cell, kind="stable")
    n = np.bincount(cell, minlength=g * g)
    head = np.stack([np.cumsum(n) - n, n], -1).reshape(-1, 4)
    items = np.concatenate([who[order], np.zeros(-len(who) % 4, np.int64)]).reshape(-1, 4)
    table = np.concatenate([head.astype(F32), items.astype(F32), parts.reshape(-1, 4)])
    return table, g, len(head), len(head) + len(items)


def pressed(z, unit):
    """Heights as they come out: half as high near the ground, never more than three leaf widths (unit, in units of size)."""
    return (F32(0.5) * z / (F32(1) + z / (F32(6) * unit))).astype(F32)


def _shape(d, P, texel):
    """Of texels at d (from each part's start) for parts P: (share covered, height of the spine, profile across it, along 0..1, across -1..1)."""
    q1, q2, w, kind = P[:, 2:4], P[:, 4:6], P[:, 6], P[:, 7]
    one = F32(1)
    t = np.clip((d * q2).sum(-1) / np.maximum((q2 * q2).sum(-1), F32(1e-12)), 0, 1).astype(F32)
    for _ in range(3):                                                          # nearest point of the curve
        B = (F32(2) * t * (one - t))[:, None] * q1 + (t * t)[:, None] * q2
        T = (F32(2) * (one - F32(2) * t))[:, None] * q1 + (F32(2) * t)[:, None] * q2
        t = np.clip(t - ((B - d) * T).sum(-1) / np.maximum((T * T).sum(-1), F32(1e-12)), 0, 1).astype(F32)
    B = (F32(2) * t * (one - t))[:, None] * q1 + (t * t)[:, None] * q2
    T = (F32(2) * (one - F32(2) * t))[:, None] * q1 + (F32(2) * t)[:, None] * q2
    e = d - B
    s = (T[:, 0] * e[:, 1] - T[:, 1] * e[:, 0]) / np.sqrt(np.maximum((T * T).sum(-1), F32(1e-12)))
    x = t * np.sqrt(t)                                                          # leaves are widest past the middle
    foot = F32(0.55) + F32(0.45) * np.minimum(F32(4) * t, one)
    half = np.where(kind == STEM, one, np.where(kind == BLADE, foot * (one - t * t * t), np.where(kind == FOOT, foot,
                                                np.sqrt(np.maximum(F32(4) * x * (one - x), F32(0))) + F32(0.10) * (one - t))))
    half = np.maximum(w * half, F32(1e-9)).astype(F32)
    wide = (half / texel).astype(F32)                                            # under half a texel: weighted so that the area stays right
    cover = np.clip(F32(0.5) + wide - np.sqrt((e * e).sum(-1)) / texel, 0, 1) * np.where(wide < F32(0.5), F32(2) * wide / ((F32(0.5) + wide) * (F32(0.5) + wide)), one)
    c = np.clip(s / half, -1, 1).astype(F32)
    cross = np.where(kind == STEM, P[:, 12] * np.sqrt(np.maximum(one - c * c, F32(0))), P[:, 11] * c + P[:, 12] * (np.abs(c) - F32(0.35) * c * c))
    z = (one - t) * (one - t) * P[:, 8] + F32(2) * t * (one - t) * P[:, 9] + t * t * P[:, 10]
    return cover.astype(F32), z.astype(F32), cross.astype(F32), t, c


def plants(ctx, inputs, p):
    w, h = ctx.size
    parts, _ = grown(ctx, p)
    density = inputs.get("density")
    if density is not None and len(parts):
        at = np.asarray(density, F32)[np.minimum((parts[:, 17] * F32(h)).astype(int), h - 1), np.minimum((parts[:, 16] * F32(w)).astype(int), w - 1)]
        parts = parts[parts[:, 18] < at]
    texel, unit = F32(1) / F32(w), F32(p["leaf"]) / F32(p["size"])
    # rank: a part that covers half the texel or more counts by its height, the others by how much they cover
    rank, H, leaf, stem = np.zeros(w * h, F32), np.zeros(w * h, F32), np.ones(w * h, F32), np.ones(w * h, F32)
    of_leaf = np.zeros(w * h, bool)
    out = {"id": np.zeros(w * h, U32), "plant": np.zeros(w * h, U32), "uv": np.zeros((w * h, 2), F32), "tip": np.zeros(w * h, F32), "dry": np.zeros(w * h, F32)}
    wh = np.array([w, h])
    for i in range(0, len(parts), 20000):
        P = parts[i: i + 20000]
        lo, hi = _box(P, float(texel))
        a = np.floor(lo * wh).astype(np.int64)
        who, x, y = _spread(a, np.minimum(np.floor(hi * wh).astype(np.int64) - a + 1, wh))
        x, y = x % w, y % h
        d = np.stack([(x.astype(F32) + F32(0.5)) / F32(w) - P[who, 0], (y.astype(F32) + F32(0.5)) / F32(h) - P[who, 1]], -1).astype(F32)
        d = d - np.floor(d + F32(0.5))
        cover, z, cross, t, v = _shape(d, P[who], texel)
        k = np.nonzero(cover > F32(0.004))[0]
        green = P[who[k], 7] != STEM
        np.multiply.at(leaf, (y * w + x)[k[green]], F32(1) - cover[k[green]])         # what every part leaves open
        np.multiply.at(stem, (y * w + x)[k[~green]], F32(1) - cover[k[~green]])
        r = np.where(cover >= F32(0.5), F32(2) + z + cross, cover).astype(F32)
        k = k[np.lexsort((-who[k], r[k]))]                                      # the highest last, so it stays
        at = (y * w + x)[k]
        k = k[r[k] > rank[at]]
        at, m = (y * w + x)[k], who[k]
        rank[at], H[at] = r[k], pressed(np.maximum(z[k], F32(0)), unit) + F32(0.8) * cross[k]
        of_leaf[at] = P[m, 7] != STEM
        out["id"][at], out["plant"][at] = P[m, 13].astype(U32), P[m, 14].astype(U32)
        out["uv"][at] = np.stack([t[k], F32(0.5) + F32(0.5) * v[k]], -1)
        out["tip"][at] = P[m, 15] + (P[m, 19] - P[m, 15]) * t[k]
        out["dry"][at] = P[m, 20] + (P[m, 21] - P[m, 20]) * t[k]
    leaf, stem = F32(1) - leaf, F32(1) - stem
    out["leaf"] = np.where(of_leaf, leaf, np.minimum(leaf, F32(1) - stem)).astype(F32)
    out["stem"] = np.where(of_leaf, np.minimum(stem, F32(1) - leaf), stem).astype(F32)
    return {"height": np.clip(H, 0, 1).reshape(h, w), **{n: v.reshape(h, w, *v.shape[1:]) for n, v in out.items()}}
