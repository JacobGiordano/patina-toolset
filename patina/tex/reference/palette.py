"""numpy reference for palette (patina/tex/wgsl/colour/palette.wgsl): a few colours laid over a surface the way nature mixes them.

Every colour has a field of its own: noise from patches of ``size`` down to the texel, plus, with ``id``, a liking of each piece for
it. Where its field is the highest the colour shows; ``blend`` lets the runners-up shine through, more in one place and less in the next
(borders of one softness everywhere look like camouflage). So there are patches in patches, torn here and fading there, any colour can lie beside any other, and hue goes its own way instead of following one brightness (or the height).

Stone, soil and rust are made of grains, and a rusty patch is a place where more of the grains are rusty. So with ``grain`` the surface is
split into small crooked cells, and each takes one colour, with the shares at its centre as its odds, a little lighter or darker than its
neighbours; ``speckle`` is how much of that shows over the plain mix. Grains under a texel count as much
less as they are smaller; the mean over many grains is the plain mix, at every render size.

The host turns the wanted shares into a head start per colour (``head_starts``), so that a colour of 10 % covers about 10 %.
"""

from __future__ import annotations

import functools

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fbm import SQRT5, octave_weight
from patina.tex.reference.fractal import noise, tilted_at

F32, U32 = np.float32, np.uint32
OCTAVES = 13
SIGMA = 0.2155                     # spread of one octave of the noise
TONE = F32(0.5)                    # a grain is up to a quarter lighter or darker than its colour
BEND = F32(0.35)                   # how crooked the grains are, in grains
UNEVEN = F32(1.1)                  # how much the softness of the borders changes over the surface


def shares_of(stops) -> np.ndarray:
    """Share of each colour. Plain colours: equal. (start, colour) pairs, as for ramp(interpolation="constant"): from its start to the next."""
    pos = np.array([s[0] for s in stops], np.float64)
    n = len(pos)
    if n == 1 or np.allclose(pos, np.arange(n) / (n - 1), atol=1e-6):
        return np.full(n, 1 / n)
    return np.maximum(np.diff(np.append(pos, 1.0)), 1e-4) / max(1.0 - pos[0], 1e-4)


def warmth(blend: float) -> float:
    return 0.04 + 0.60 * blend


@functools.lru_cache(maxsize=64)
def _head_starts(shares: tuple, blend: float) -> tuple:
    n = len(shares)
    i = np.arange(4096, dtype=U32)
    draw = lambda k: np.maximum(rng.u01(rng.hash2(U32(77), i, U32(k))).astype(np.float64), 1e-7)              # noqa: E731
    z = np.stack([np.sqrt(-2 * np.log(draw(2 * k))) * np.cos(2 * np.pi * draw(2 * k + 1)) for k in range(n)], -1)
    want, b = np.array(shares), np.log(np.array(shares)) * 0.5
    for _ in range(80):
        e = (z + b) / warmth(blend)
        w = np.exp(e - e.max(-1, keepdims=True))
        got = (w / w.sum(-1, keepdims=True)).mean(0)
        b += 0.5 * (np.log(want) - np.log(np.maximum(got, 1e-6)))
        b -= b.mean()
    return tuple(b)


def palette_table(stops, blend) -> np.ndarray:
    """float32 (n, 4): head start and linear colour."""
    b = _head_starts(tuple(shares_of(stops)), round(float(blend), 6))
    return np.array([(h, *s[1:4]) for h, s in zip(b, stops)], F32)


def octave_gain(detail: float) -> tuple[float, float]:
    """Strength of each octave against the one before (0.55 calm, 0.95 every size alike) and the factor that gives the sum a spread of 1."""
    gain = 0.55 + 0.40 * float(detail)
    return gain, float(1 / (SIGMA * np.sqrt(sum(gain ** (2 * o) for o in range(9)))))


def grain_cells(grain: float, w: int) -> tuple[int, float]:
    """Grains per tile and how much of a single grain a texel shows; grain in texels, 0 = none."""
    if grain <= 0:
        return 1, 0.0
    return max(int(np.floor(w / float(grain) + 0.5)), 1), min(float(grain), 1.0)


def grain_draw(key, U, V, n: int, w: int):
    """The grain each texel lies in (one jittered point per cell): two numbers 0..1 and its centre in tile coordinates.
    Big grains reach further than small ones, which makes their borders round, and a noise bends them."""
    x = (U * F32(n) + BEND * noise(rng.hash_seed(key, U32(91)), U, V, n * 2, w, 2, 0.5)).astype(F32)
    y = (V * F32(n) + BEND * noise(rng.hash_seed(key, U32(92)), U, V, n * 2, w, 2, 0.5)).astype(F32)
    ix, iy = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    fx, fy = (x - np.floor(x)).astype(F32), (y - np.floor(y)).astype(F32)
    near, out, tone = np.full(U.shape, F32(1e9)), np.zeros(U.shape, F32), np.zeros(U.shape, F32)
    cu, cv = U, V
    for gy in (-2, -1, 0, 1, 2):
        for gx in (-2, -1, 0, 1, 2):
            h = rng.hash2(key, ((ix + gx) % n).astype(U32), ((iy + gy) % n).astype(U32))
            dx = F32(gx) + rng.u01(rng.hash2(h, U32(0), U32(0))) - fx
            dy = F32(gy) + rng.u01(rng.hash2(h, U32(1), U32(0))) - fy
            reach = F32(0.55) + F32(0.9) * rng.u01(rng.hash2(h, U32(4), U32(0)))
            d = ((dx * dx + dy * dy) / (reach * reach)).astype(F32)
            closer = d < near
            near, out = np.where(closer, d, near), np.where(closer, rng.u01(rng.hash2(h, U32(2), U32(0))), out).astype(F32)
            tone = np.where(closer, rng.u01(rng.hash2(h, U32(3), U32(0))), tone).astype(F32)
            cu, cv = np.where(closer, (x + dx) / F32(n), cu).astype(F32), np.where(closer, (y + dy) / F32(n), cv).astype(F32)
    return out, tone, cu - np.floor(cu), cv - np.floor(cv)


def base_frequency(size: float, w: int) -> int:
    """Lattice cells per tile of the largest octave; size in texels."""
    return max(int(np.floor(w / (float(size) * 2.236068) + 0.5)), 1)


def palette(ctx, inputs, p):
    w, h = ctx.size
    table = palette_table(p["colors"], p["blend"])
    U, V = np.meshgrid(((np.arange(w, dtype=F32) + F32(0.5)) / F32(w)).astype(F32), ((np.arange(h, dtype=F32) + F32(0.5)) / F32(h)).astype(F32))
    s = rng.hash_seed(ctx.seed, p["seed"])
    ident = inputs.get("id")
    pieces = F32(p["pieces"]) if ident is not None else F32(0)
    ident = np.zeros((h, w), U32) if ident is None else np.asarray(ident).astype(U32).reshape(h, w)
    f0 = base_frequency(p["size"], w)
    gain, norm = (F32(x) for x in octave_gain(p["detail"]))
    cells, single = grain_cells(p["grain"], w)
    speckle = F32(p["speckle"])
    finest = w
    if single > 0:
        draw, tone, cu, cv = grain_draw(rng.hash2(rng.hash_seed(s, U32(51)), ident, U32(3)), U, V, cells, w)
        if single >= 1:
            U, V, finest = cu, cv, cells                      # one place, and so one colour, per grain

    def field(key, octaves):
        total, amp = np.zeros((h, w), F32), F32(1)
        for o in range(octaves):
            f = f0 << o
            weight = octave_weight(o, f, finest, SQRT5)
            if weight <= 0:
                break
            total = (total + amp * weight * tilted_at(rng.hash_seed(key, U32(o)), o, U, V, f)).astype(F32)
            amp = F32(amp * gain)
        return total

    score = []
    for k in range(len(table)):
        key = rng.hash2(rng.hash_seed(s, U32(k)), ident, U32(3))
        total = field(key, OCTAVES)
        liking = F32(2) * (rng.u01(rng.hash2(key, U32(91), U32(0))) + rng.u01(rng.hash2(key, U32(92), U32(0))) + rng.u01(rng.hash2(key, U32(93), U32(0))) - F32(1.5))
        score.append(table[k, 0] + np.sqrt(F32(1) - pieces) * norm * total + np.sqrt(pieces) * liking)
    score = np.stack(score, -1).astype(F32)
    best = score.max(-1, keepdims=True)
    soft = F32(warmth(p["blend"])) * np.exp(UNEVEN * np.sqrt(F32(1) - pieces) * norm * field(rng.hash2(rng.hash_seed(s, U32(50)), ident, U32(3)), 4))
    share = np.exp((score - best) / soft[..., None]).astype(F32)
    out = ((share[..., None] * table[None, None, :, 1:]).sum(-2) / share.sum(-1, keepdims=True)).astype(F32)
    pick = score.argmax(-1)
    if single > 0:
        draw = draw * share.sum(-1)
        upto = np.cumsum(share, -1).astype(F32)
        own = np.minimum((upto <= draw[..., None]).sum(-1), len(table) - 1)
        past = np.clip((draw[..., None] - upto[..., :-1]) / (F32(0.05) * share.sum(-1, keepdims=True)) + F32(0.5), 0, 1).astype(F32)      # not a hard step: a rounding error must not flip a grain
        one = table[0, 1:] + (past[..., None] * (table[1:, 1:] - table[:-1, 1:])).sum(-2)
        out = out + F32(single) * speckle * (one * (F32(1) + TONE * (tone - F32(0.5)))[..., None] - out)
        pick = np.where(single * speckle >= 0.5, own, pick)
    return {"color": np.concatenate([out, np.ones((h, w, 1))], -1).astype(F32), "pick": (pick + 1).astype(U32)}


def palette_range(params):
    cols = [c for s in params["colors"] for c in s[1:]]
    return {"color": (min(cols) * 0.75, max(cols) * 1.25)}
