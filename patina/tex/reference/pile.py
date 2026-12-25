"""numpy reference for pile (patina/tex/wgsl/pattern/pile.wgsl): carpet, plush, towel, fleece, artificial turf, strand by strand.

One tuft stands in every cell of a loose grid: a bundle of strands with its root in the backing and its tip somewhere else, because it
leans (``lean`` along ``angle``, each its own way with ``stray``) and because neighbours lie against each other in clumps that part along
the way they lie (``clump``). Every strand is drawn: a cut one goes from its place in the root to its own tip, bends and is crimped the
more the bundle opened up (``splay``); a loop goes up and comes down again and its strands wind round each other as in spun yarn
(``twist``). Over a texel the highest strand is the one that is seen, so strands and tufts hide one another as they do; loose fibres mix
with the next ones where both are equally high. Between the strands the dense inside of the tuft is seen, dark. What is thinner than a
texel is drawn a texel wide, its single hairs fade out.

height: 1 = the tallest tips, 0 = the backing. tone: strand by strand and tuft by tuft lighter or darker, dark at the root.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise, perlin, smooth

F32, U32 = np.float32, np.uint32
KINDS = ("cut", "loop")
TAU, ONE, HALF = F32(6.2831853), F32(1), F32(0.5)


def _f(a):
    return np.asarray(a, F32)


def _rnd(key, n):
    return _f(rng.u01(rng.hash2(key, U32(n), U32(0))))


def _pair(key, n):
    h = rng.hash2(key, U32(n), U32(0))
    return _f(_f(h & U32(0xFFFF)) / F32(65536)), _f(_f(h >> U32(16)) / F32(65536))


def _thread(key, x, y, n):
    """Short fibres side by side: x counts the fibres, y runs along them, each starts and ends at its own place. -0.5..0.5"""
    i, v = np.floor(x), F32(0)
    w = smooth(0.0, 1.0, _f(x - i))
    for o in (0, 1):
        k = rng.hash2(key, (i.astype(np.int64) + 4096 + o).astype(U32), U32(n))
        at = _f(_f(y + F32(4096)) + _f(rng.u01(k)))
        j = np.floor(at)
        a, b = (_f(rng.u01(rng.hash2(k, j.astype(U32) + U32(e), U32(1)))) for e in (0, 1))
        v = _f(v + (a + (b - a) * smooth(0.0, 1.0, _f(at - j))) * (w if o else ONE - w))
    return _f(v - HALF)


def _clumps(s, x, y, k, way):
    """Where the pile stands up in clumps (high) and parts (low); k clumps per tile, drawn out along the way the tufts lie."""
    v = F32(0)
    for o in range(-2, 3):
        qx, qy = _f(x + F32(0.45) * F32(o) * way[0]), _f(y + F32(0.45) * F32(o) * way[1])
        v = _f(v + F32(0.35) * (perlin(s, qx, qy, k) + F32(0.4) * perlin(rng.hash_seed(s, 1), _f(qx * F32(2)), _f(qy * F32(2)), (2 * k[0], 2 * k[1]))))
    return v


def _rise(s, loops):
    """How high a strand stands along its way: a cut one goes up to its tip, a loop comes down again."""
    return _f(HALF + HALF * (np.sin(F32(3.1415927) * s) if loops else np.power(s, F32(0.8))))


def _strand(e, key, tuft, p, count, texel, loops):
    """Strand e of the tufts: which texels it covers and there (cover, height, tone)."""
    qx, qy, lx, ly, R, tall, shade = tuft
    splay, twist = F32(p["splay"]), F32(p["twist"])
    kf = rng.hash2(key, U32(64 + e), U32(5))
    (a, r), (u1x, u1y), (u2x, u2y), (u3x, u3y) = (_pair(kf, n) for n in (1, 2, 3, 4))
    a, r = _f(TAU * a), np.sqrt(r)
    if loops:
        dx, dy, vx, vy = lx, ly, qx, qy
    else:
        ox, oy = (_f(F32(0.45) * r * R * g(a)) for g in (np.cos, np.sin))
        b, far = _f(a + F32(2.5) * twist), _f(r * R * (F32(0.75) + HALF * splay * u1x))
        reach = F32(0.75) + F32(0.4) * u1y
        dx, dy = _f(lx * reach + far * np.cos(b) - ox), _f(ly * reach + far * np.sin(b) - oy)
        vx, vy = _f(qx - ox), _f(qy - oy)
    long = np.maximum(_f(np.sqrt(dx * dx + dy * dy)), F32(1e-3))
    cx, cy = _f(dx / long), _f(dy / long)
    t = np.clip(_f((vx * cx + vy * cy) / long), F32(0), ONE)
    # a loop is spun yarn, its strands wind round it; a cut strand bends its own way and is crimped
    wind = _f(a + F32(9) * twist * t)
    if loops:
        bow = _f(F32(0.7) * r * R * np.cos(wind))
    else:
        bow = _f(splay * (F32(1.6) * long * (u2x - HALF) * t * (ONE - t) + F32(0.05) * np.sin(_f(TAU * (F32(1.5) * long * t + u2y)))))
    fx, fy = _f(vx - dx * t + bow * cy), _f(vy - dy * t - bow * cx)
    thin = ONE if loops else _f((ONE - HALF * t * t * t) * (ONE - F32(0.3) * np.minimum(long, ONE)))
    thick = _f(F32(0.8) * R / np.sqrt(count) * thin)
    w = np.maximum(thick, F32(0.6) * texel)                                                          # drawn a texel wide at least, but no higher
    x = _f(np.sqrt(fx * fx + fy * fy) / w)
    edge = _f(F32(0.15) + F32(0.35) * splay + HALF * texel / w)
    cover = smooth(_f(ONE + edge), _f(ONE - edge), x)
    on = np.nonzero(cover > 0)[0]
    kf, r, R, t, long, thick, w, x, wind, u3x, u3y, tall, shade = (q[on] for q in (kf, r, R, t, long, thick, w, x, wind, u3x, u3y, tall, shade))
    across = _f((fy[on] * cx[on] - fx[on] * cy[on]) / w)
    hair = _f(smooth(0.7, 2.0, _f(F32(0.7) * w / texel)) * _thread(kf, _f(F32(1.5) * across + F32(8)), _f(F32(3) * long * t), 7))
    top = np.sqrt(np.maximum(_f(ONE - x * x), F32(0)))
    lift = _f(F32(0.7) * r * R * np.sin(wind)) if loops else _f(F32(0.3) * (ONE - r * r) - F32(0.1) * u3x)
    z = _f(tall * _rise(t, loops) + lift + (ONE - F32(0.7) * splay) * thick * top + F32(0.3) * thick * hair)
    tone = _f(F32(0.25) + F32(0.35) * t + HALF * (u3y - HALF) + F32(0.15) * top + F32(0.6) * hair + shade)
    return on, cover[on], z, tone


def pile(ctx, inputs, p):
    w, h = ctx.size
    W, n = F32(w), int(p["count"])
    m = max(int(np.floor(F32(n) * F32(h) / W + HALF)), 1)
    lean, stray, clump, splay, uneven = (F32(p[a]) for a in ("lean", "stray", "clump", "splay", "uneven"))
    count, strands, loops, texel = F32(p["fibres"]), int(p["fibres"]), p["kind"] == "loop", F32(min(F32(n) / W, HALF))
    seed = rng.hash_seed(ctx.seed, p["seed"])
    U, V = np.meshgrid(((np.arange(w, dtype=F32) + HALF) / W).astype(F32), ((np.arange(h, dtype=F32) + HALF) / F32(h)).astype(F32))
    X, Y = (_f(a * F32(b) + F32(0.2) * splay * noise(rng.hash_seed(seed, s), U, V, 2 * n, W, 3, 0.45)).ravel() for a, b, s in ((U, n, 901), (V, m, 902)))
    heading = F32(p["angle"]) * F32(0.017453293)
    way = np.cos(heading), -np.sin(heading)
    k = tuple(max(int(np.floor(F32(a) / F32(10) + HALF)), 1) for a in (n, m))
    skey = rng.hash_seed(seed, 903)
    home_i, home_j = np.floor(X).astype(np.int64), np.floor(Y).astype(np.int64)
    hard, felt = (F32(60) + (F32(a) - F32(60)) * splay for a in (11, 7))                             # loose fibres mix with the next ones, in height more than in colour
    best, ident = np.full(X.shape, F32(-9)), np.zeros(X.shape, U32)
    weight, mass, high, tone = (np.zeros(X.shape, F32) for _ in range(4))

    def add(at, cover, z, shade, me):
        part, body = (_f(cover * np.exp(_f(a * (z - F32(1.2))))) for a in (hard, felt))
        weight[at] += part
        mass[at] += body
        high[at] += _f(body * z)
        tone[at] += _f(part * shade)
        top = (cover > HALF) & (z > best[at])
        best[at[top]], ident[at[top]] = z[top], me[top]

    for dj in range(-2, 3):
        for di in range(-2, 3):
            i, j = home_i + di, home_j + dj
            wi, wj = np.mod(i, n), np.mod(j, m)
            key = rng.hash2(seed, wi.astype(U32), wj.astype(U32))
            rx, ry = _f(_f(i) + HALF + F32(0.8) * (_rnd(key, 1) - HALF)), _f(_f(j) + HALF + F32(0.8) * (_rnd(key, 2) - HALF))
            ax, ay = _f(rx / F32(n) * F32(k[0])), _f(ry / F32(m) * F32(k[1]))
            f = _clumps(skey, ax, ay, k, way)
            gx, gy = (_f((_clumps(skey, _f(ax + F32(a)), _f(ay + F32(b)), k, way) - f) * F32(10)) for a, b in ((0.1, 0), (0, 0.1)))
            turn = _f(heading + TAU * stray * (_rnd(key, 3) - HALF))
            reach = F32(0.9) if loops else _f(F32(1.1) * lean * (F32(0.6) + F32(0.8) * _rnd(key, 4)))
            lx, ly = _f(reach * np.cos(turn) + HALF * clump * gx), _f(-reach * np.sin(turn) + HALF * clump * gy)
            cut = np.minimum(ONE, F32(1.05) / np.maximum(_f(np.sqrt(lx * lx + ly * ly)), F32(1e-6)))
            lx, ly = _f(lx * cut), _f(ly * cut)
            foot = HALF if loops else F32(0)
            qx, qy = _f(X - rx + foot * lx), _f(Y - ry + foot * ly)
            R = _f(F32(0.34 if loops else 0.6) * (ONE + F32(0.3) * uneven * (_rnd(key, 5) - HALF)))
            s = np.clip(_f((qx * lx + qy * ly) / np.maximum(_f(lx * lx + ly * ly), F32(1e-6))), F32(0), ONE)
            fx, fy = _f(qx - lx * s), _f(qy - ly * s)
            d = _f(np.sqrt(fx * fx + fy * fy) / R)
            tall = _f(ONE - F32(0.4) * uneven * _rnd(key, 6) + F32(0.6) * clump * f)
            shade, me = _f(F32(0.35) * uneven * (_rnd(key, 8) - HALF)), (wj * n + wi + 1).astype(U32)
            at = np.nonzero(d < F32(2))[0]
            key, qx, qy, lx, ly, R, s, fx, fy, d, tall, shade, me = (q[at] for q in (key, qx, qy, lx, ly, R, s, fx, fy, d, tall, shade, me))
            # the dense inside of the tuft: what is seen between its strands
            deep = _f(smooth(0.7, 2.0, _f(F32(0.08) * R / texel)) * _thread(key, _f(F32(12) * (fx * way[1] - fy * way[0]) / R + F32(32)), _f(F32(3) * s), 9))
            inside = _f(tall * _rise(s, loops) + F32(0.3) * (ONE - d * d) - F32(0.3) + F32(0.08) * deep)
            add(at, np.ones(at.shape, F32), inside, _f(F32(0.12) + F32(0.2) * s + HALF * deep + shade), me)
            for e in range(strands):
                on, cover, z, light = _strand(e, key, (qx, qy, lx, ly, R, tall, shade), p, count, texel, loops)
                add(at[on], cover, z, light, me[on])
    weight, mass = (np.maximum(a, F32(1e-30)) for a in (weight, mass))
    z, tone, ident = (a.reshape(U.shape) for a in (_f(high / mass / F32(1.6)), _f(tone / weight), ident))
    return {"height": np.clip(z, 0, 1).astype(F32), "id": ident.astype(U32), "tone": np.clip(tone, 0, 1).astype(F32), "gap": smooth(0.62, 0.3, z)}
