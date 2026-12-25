"""numpy reference for tufted (patina/tex/wgsl/pattern/tufted.wgsl): a padded cover held down by buttons.

The buttons stand in rows, every second row half a step aside (diamond) or straight below each other (square). Everything is measured from
the buttons near a texel (two cells each way):

- each pulls a dent into the padding: flat at the button, falling off with a power of the distance (measured on an upholstery scan: 1.25);
- the cloth is cut larger than the seat, and the spare cloth is tucked in along lines from button to button: the upper cloth rolls over
  the lower one, which dives under it (``pleat``). Or a round cord is sewn in there (``cord``), measured on a leather seat: one panel is
  sewn on higher, with a slit a fifth of the cord wide beside it, the other lies a third of the cord lower and rises again within a few cords;
  the cord thins to 0.6 where it runs in under a button, and the stitches pucker the cover beside it;
- what is left over runs from the button in short straight creases, in a diamond always one each way to the next button in the row
  (``wrinkle``);
- the button is a dome with a gap around it.

height: 1 = the top of the padding, 0 = as deep as a button sits between its neighbours. pull: how far the cloth's own pattern is drawn
towards the buttons and into the tucks, 1 = 0.2 of the tile width.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise, smooth

F32, U32 = np.float32, np.uint32
PATTERNS = ("diamond", "square")
CREASES, PULL = 6, F32(0.2)


def _f(a):
    return np.asarray(a, F32)


def _rnd(key, n):
    return _f(rng.u01(rng.hash2(key, U32(n), U32(0))))


def _along(key, x):
    """Uneven all along a line, -0.5..0.5"""
    i = np.floor(x)
    a, b = (_f(rng.u01(rng.hash2(key, (i.astype(np.int64) + 4096 + o).astype(U32), U32(7)))) for o in (0, 1))
    return _f(a + (b - a) * smooth(0.0, 1.0, _f(x - i)) - F32(0.5))


def tufted(ctx, inputs, p):
    w, h = ctx.size
    one, half, W = F32(1), F32(0.5), F32(w)
    aspect, u, pleat = F32(F32(h) / W), F32(p["uneven"]), F32(p["pleat"])
    diamond = p["pattern"] == "diamond"
    C, R = int(p["count"][0]), int(p["count"][1])
    R += (R & 1) if diamond else 0
    U, V = np.meshgrid(((np.arange(w, dtype=F32) + half) / W).astype(F32), ((np.arange(h, dtype=F32) + half) / F32(h)).astype(F32))
    X, Y = U, _f(V * aspect)
    cx, cy = F32(one / F32(C)), F32(aspect / F32(R))
    P, reach = F32(np.sqrt(cx * cy)), F32(F32(2.1) * min(cx, cy))
    S, c = min(F32(half * F32(p["button"]) / W), F32(F32(0.35) * min(cx, cy))), min(F32(half * F32(p["cord"]) / W), F32(F32(0.15) * min(cx, cy)))  # what fits
    core = max(S, F32(F32(0.08) * P))
    fade = F32(2.2) - F32(1.6) * F32(p["plump"])
    seed = rng.hash_seed(ctx.seed, p["seed"])
    sway = noise(rng.hash_seed(seed, 901), U, V, 2 * max(C, R), W, 3, 0.4)
    lump = noise(rng.hash_seed(seed, 902), U, V, max(C, R), W, 5, 0.5)
    home_i, home_j = np.floor(U * F32(C)).astype(np.int64), np.floor(V * F32(R)).astype(np.int64)

    def spot(i, j):
        key = rng.hash2(seed, np.mod(i, C).astype(U32), np.mod(j, R).astype(U32))
        shift = F32(0.25) + half * _f(j & 1) if diamond else half
        off = F32(0.16) * (F32(u * F32(0.45)) if c > 0 else u)                                              # a cord is laid along a line
        x = _f((_f(i) + shift + off * (_rnd(key, 1) - half)) / F32(C))
        y = _f((_f(j) + half + off * (_rnd(key, 2) - half)) / F32(R) * aspect)
        return x, y, _f(one - F32(0.35) * u * _rnd(key, 3)), key

    def sink(r):
        e2 = _f((r / core) * (r / core))
        return _f(np.power(one + e2 * e2, F32(-0.25) * fade) * smooth(reach, half * reach, r))

    def regular(x, y):                                                                                     # the dent between regular buttons, measured from one of them
        s = F32(0)
        for j in range(-2, 3):
            for i in range(-2, 3):
                dx, dy = x - (F32(i) + (half * F32(j & 1) if diamond else F32(0))) * cx, y - F32(j) * cy
                s = F32(s + sink(F32(np.sqrt(dx * dx + dy * dy))))
        return s

    zero = lambda: np.zeros(U.shape, F32)                                                                  # noqa: E731
    dent, tuck, fine, fold, round_, line, rub, px, py, sx, sy, near = (*(zero() for _ in range(11)), np.full(U.shape, F32(1e6)))
    for dj in range(-2, 3):
        for di in range(-2, 3):
            i, j = home_i + di, home_j + dj
            ax, ay, az, key = spot(i, j)
            qx, qy = _f(X - ax), _f(Y - ay)
            r = _f(np.sqrt(qx * qx + qy * qy))
            win = smooth(reach, half * reach, r)
            dent += _f(az * sink(r))
            g = _f(F32(0.6) * np.exp(-r / (F32(0.3) * P)) * win)
            px, py = _f(px + qx * g), _f(py + qy * g)
            phase, turn = _f(F32(6.2831853) * _rnd(key, 4)), _f(F32(3) * u * (_rnd(key, 5) - half))
            oval = _f(r * (one + F32(0.09) * u * ((qx * qx - qy * qy) * np.cos(phase) + F32(2) * qx * qy * np.sin(phase)) / np.maximum(r * r, F32(1e-12))))
            mine = oval < near
            near = np.where(mine, oval, near)
            sx = np.where(mine, _f(qx * (np.cos(turn) - one) - qy * np.sin(turn)), sx)
            sy = np.where(mine, _f(qx * np.sin(turn) + qy * (np.cos(turn) - one)), sy)
            low = _f(F32(0.6) + F32(0.4) * qy / np.maximum(r, F32(1e-6)))
            rub = np.maximum(rub, _f(low * np.exp(-np.maximum(r - core, F32(0)) / (half * core))))
            # short straight creases, wherever the cloth had to go
            for k in range(CREASES + (4 if diamond else 0)):
                hk = rng.hash2(key, U32(10 + k), U32(1))
                r1, r2 = _rnd(hk, 1), _rnd(hk, 2)
                turn, much = _f((F32(k) + r1) / F32(CREASES) * F32(6.2831853)), _f(r2 * r2)
                if k >= CREASES:                                                                           # to the next button in the row; up and down
                    row = k < CREASES + 2
                    turn = _f(F32(0 if row else 1.5707963) + F32(k & 1) * F32(3.1415927) + F32(0.12 if row else 0.9) * (r1 - half))
                    much = _f(F32(0.4 if row else 0.8) * r2 + F32(0.6 if row else 0.4))
                dx, dy = _f(np.cos(turn)), _f(np.sin(turn))
                s = _f(qx * dx + qy * dy)
                d = _f(np.abs(qx * dy - qy * dx + F32(0.8) * (_rnd(hk, 4) - half) * s * s / P + F32(0.02) * P * sway) / (F32(0.034 if k >= CREASES else 0.022) * P * (half + np.maximum(s, F32(0)) / (F32(0.3) * P))))
                fine += _f(much * np.exp(-np.maximum(s - core, F32(0)) / ((F32(0.08) + F32(0.22) * _rnd(hk, 3)) * P)) * smooth(F32(0.8) * core, F32(1.6) * core, s)
                           * (np.exp(F32(-0.7) * d * d) - F32(0.35) * np.exp(-d * d / F32(9))) * win)
            # the tucks, or the cord, to the two buttons below (diamond) or to the right and below (square)
            for k in range(2):
                bx, by, _, _ = spot(i + (j & 1) - k, j + 1) if diamond else (spot(i, j + 1) if k else spot(i + 1, j))
                vx, vy = _f(bx - ax), _f(by - ay)
                L = _f(np.sqrt(vx * vx + vy * vy))
                dx, dy = _f(vx / L), _f(vy / L)
                t = _f((qx * dx + qy * dy) / L)
                on = _f((t > 0) & (t < 1))
                hk = rng.hash2(key, U32(k), U32(2))
                bow = _f((F32(0.04 if diamond else 0) + F32(0.12 if diamond else 0.05) * (_rnd(hk, 1) - half) * u) * L * F32(4) * t * (one - t))
                side = np.where(dx < F32(-0.2), -one, one)
                d = _f((qy * dx - qx * dy) * side + bow + F32(0.012 if c > 0 else 0.04) * u * P * sway)                         # < 0: the upper cloth
                ends = _f(np.minimum(t, one - t) * L)
                deep = _f((F32(0.3) + F32(0.7) * np.exp(-np.maximum(ends - core, F32(0)) / (F32(0.22) * P))) * (one + ((F32(0.4) + F32(1.2) * _rnd(hk, 2)) - one) * u))
                if c > 0:
                    # The cord is sewn in under one panel and on top of the other: a narrow slit on the high side, a step down on the low
                    # side. It gets thinner where it runs in under a button, and the stitches pucker the cloth beside it.
                    high = d * np.where(_rnd(hk, 3) < half, one, -one) > 0
                    s = _f(t * L)
                    pucker = _f(F32(smooth(0.7, 2.0, F32(half * c * W))) * _along(rng.hash2(hk, U32(7), U32(0)), _f(F32(2) * s / c + F32(0.4) * np.abs(d) / c)))
                    slim = _f(F32(0.6) + F32(0.4) * smooth(0.0, F32(0.2) * P, _f(ends - S))) if S > 0 else one
                    thick = _f(c * slim * (one + F32(0.1) * u * _along(rng.hash2(hk, U32(8), U32(0)), _f(F32(0.15) * s / c)) + F32(0.1) * pucker))
                    far, x = np.maximum(_f(np.abs(d) - thick), F32(0)), _f(d / thick)
                    own = on * _f((np.abs(x) < 1) & (round_ <= 0)) * F32(0.05)                                 # another strip of leather
                    px, py = _f(px + own * dx), _f(py + own * dy)
                    round_ = np.maximum(round_, on * _f(np.sqrt(np.maximum(one - x * x, F32(0)))))
                    wl = F32(0.2) * c
                    wide = max(wl, F32(0.7) / W)
                    edge = _f(wl / wide * np.exp(-(far / wide) * (far / wide)))
                    line = np.maximum(line, on * _f(edge * np.where(high, one, F32(0.6))))
                    fit = smooth(F32(0.3) * S, F32(S + F32(0.1) * P), ends)
                    a, b = _f(F32(0.3) + F32(1.1) * _rnd(hk, 4)), _f(F32(0.02) + F32(0.08) * _rnd(hk, 5))
                    drop = _f(F32(0.16) * (F32(0.8) + (a - F32(0.8)) * u) * np.exp(-far / ((F32(0.05) + (b - F32(0.05)) * u) * P)))
                    press = _f(np.where(high, F32(0.09) * edge + F32(0.03) * np.exp(-far / (F32(0.8) * c)), drop) + F32(0.03) * pucker * np.exp(-far / (F32(1.4) * c)))
                    fold = np.maximum(fold, on * _f(fit * press))
                else:
                    lip = _f((d + F32(0.035) * P) / (F32(0.022) * P))
                    lap = np.exp(-lip * lip)
                    roll = np.exp(np.where(d < 0, d / (F32(0.012) * P), -d / (F32(0.035) * P)))
                    tuck = np.maximum(tuck, on * _f(deep * (roll - F32(0.22) * lap)))
                    wl = F32(0.006) * P
                    wide = max(wl, F32(0.7) / W)
                    line = np.maximum(line, on * _f(pleat * deep * wl / wide * np.exp(-(d / wide) * (d / wide))))
                    rub = np.maximum(rub, on * _f(F32(0.7) * pleat * deep * lap))
                    g = on * _f(side * np.where(d < 0, -one, one) * F32(0.05) * P * pleat * np.exp(-np.abs(d) / (F32(0.12) * P)) * smooth(0.0, F32(0.1) * P, ends))
                    px, py = _f(px - dy * g), _f(py + dx * g)
    broken = np.clip(F32(0.6) + F32(2.4) * noise(rng.hash_seed(seed, 903), U, V, 6 * max(C, R), W, 8, 0.75), 0, 1).astype(F32)
    out = smooth(F32(0.95) * S, F32(1.3) * S, near) if S > 0 else np.ones(U.shape, F32)                      # not under the button
    top = regular(half * cx, max(half * (cy - F32(0.25) * cx * cx / cy), F32(0)) if diamond else half * cy)
    sag = _f((dent - top) / (regular(F32(0), F32(0)) - top))
    bare = _f(round_ <= 0)
    z = _f(-sag - out * (F32(0.3) * pleat * tuck + bare * (F32(0.35) * F32(p["wrinkle"]) * fine + fold)) + F32(0.10) * u * lump)
    z = _f(z + (one - bare) * (smooth(F32(0.8) * S, F32(1.02) * S, near) if S > 0 else one) * (F32(0.11) * round_ - F32(0.045)))
    button = zero()
    if S > 0:
        x = _f(near / S)
        button = smooth(S + F32(0.6) / W, S - F32(0.6) / W, near)
        a, b = z - F32(0.07) * broken * np.exp(-np.maximum(near - S, F32(0)) / (F32(0.2) * S)), -sag + F32(0.12) - F32(0.36) * F32(p["sunk"]) + F32(0.16) * np.power(np.maximum(one - x * x, F32(0)), F32(0.7))
        z = _f(a + (b - a) * button)
        e = _f((near - S) / (F32(0.06) * S))
        line, rub = np.maximum(line * out, _f(F32(0.7) * broken * np.exp(-e * e) * (one - button))), rub * out
    rub = np.maximum(rub, F32(0.8) * round_ * out)
    pull = np.stack([px + (sx - px) * button, py + (sy - py) * button], -1) / PULL
    return {"height": np.clip(F32(0.92) + z / F32(1.2), 0, 1).astype(F32), "button": button, "cord": _f((round_ > 0) * out * (one - button)), "line": np.clip(line, 0, 1).astype(F32),
            "rub": _f(np.clip(rub * broken, 0, 1) * (one - button)), "pull": np.clip(pull, -1, 1).astype(F32)}
