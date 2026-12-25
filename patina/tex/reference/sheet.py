"""A thin sheet of cloth, leather or tarpaulin that settles into its shape: the host maths of folded.

Cloth hardly stretches but bends at almost no cost, so where it has more length than room it does not swell into round bumps: it
bends one way at a time, into folds that run from one point where it is held to the next, with flat faces between them. No sum of
noises does that, so this module solves the sheet itself (Foeppl-von Karman plate, on a periodic grid):

- ``w`` is the height. The strain is what w uses up of the slack: (wx wx / 2 - cxx, wx wy / 2 - cxy, wy wy / 2 - cyy).
- In-plane the sheet is always in balance. Without Poisson effect only the part of the strain across the wave vector is left
  (``Sheet.stress``), so u and v never have to be stored.
- Bending pulls towards ``rest``: the curvature the sheet was creased to by folding and handling.
- A bed holds it near 0: ``bed``, a floor or its own weight.

The shape is found from coarse to fine by descending with momentum. Every step is held back by the steepest slope of the moment,
so it cannot blow up. Lengths in tile widths, stiffness against stretching 1, so bending is thick^2 / 12.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng

F32, U32 = np.float32, np.uint32


class Dice:
    """Uniform random numbers in [0, 1) from a stream: dice() is one, dice(3, 4) an array; a new key for every call."""

    def __init__(self, seed):
        self.seed, self.k = U32(seed), 0

    def __call__(self, *shape):
        self.k += 1
        r = rng.u01(rng.hash2(rng.hash_seed(self.seed, U32(self.k)), np.arange(int(np.prod(shape)), dtype=U32), U32(7))).astype(np.float64)
        return r.reshape(shape) if shape else float(r[0])


def forth(a):
    """To waves. The even norm keeps numpy in single precision, three times as fast."""
    return np.fft.rfft2(a, norm="ortho")


def back(a):
    n = len(a)
    return np.fft.irfft2(a, s=(n, n), norm="ortho")


def waves(n: int):
    """(kx, ky) of a real n x n Fourier transform, radians per tile."""
    ky, kx = np.meshgrid(np.fft.fftfreq(n, 1 / n), np.fft.rfftfreq(n, 1 / n), indexing="ij")
    return 2 * np.pi * kx, 2 * np.pi * ky


def clouds(key, n: int, f: float):
    """Smooth random field on an n x n grid, about f lumps across, mean 0, spread 1."""
    y, x = np.mgrid[0:n, 0:n].astype(U32)
    kx, ky = waves(n)
    a = back(forth(rng.u01(rng.hash2(U32(key), x, y))) * np.exp(-(kx * kx + ky * ky) / (2 * (2 * np.pi * f) ** 2)))
    a = a - a.mean()
    return (a / a.std()).astype(F32)


class Sheet:
    def __init__(self, n, thick, bed):
        self.n, self.bend = n, thick * thick / 12
        kx, ky = waves(n)
        inside = np.exp(-36 * (np.maximum(np.abs(kx), np.abs(ky)) / (np.pi * n)) ** 10)                    # products of finer waves would fold back
        k2 = kx * kx + ky * ky
        q = np.where(k2 > 0, k2, 1)
        self.dx, self.dy, self.k2 = (1j * kx * inside).astype(np.complex64), (1j * ky * inside).astype(np.complex64), k2.astype(F32)
        self.txx, self.txy, self.tyy = (np.where(k2 > 0, a / q, 0).astype(F32) for a in (ky * ky, -kx * ky, kx * kx))
        self.stiff, self.inside = (self.bend * k2 * k2 + bed).astype(F32), inside.astype(F32)
        self.second = [(a * inside).astype(F32) for a in (-kx * kx, -kx * ky, -ky * ky)]

    def soft(self, a):
        """A field of the finest grid on this one, creases drawn just wide enough for it (or they ring)."""
        return back(forth(_box(a, self.n)) * np.exp(F32(-0.32 / self.n ** 2) * self.k2))

    def stress(self, wx, wy, slack):
        e = [forth(a) for a in (F32(0.5) * wx * wx - slack[0], F32(0.5) * wx * wy - slack[1], F32(0.5) * wy * wy - slack[2])]
        q, out = self.txx * e[0] + 2 * self.txy * e[1] + self.tyy * e[2], []
        for t, a in zip((self.txx, self.txy, self.tyy), e):
            f = t * q
            f[0, 0] = a[0, 0]
            out.append(back(f))
        return out

    def creased(self, rest):
        """The push of the creases (rest curvature xx, xy, yy), in Fourier space."""
        return self.bend * (self.second[0] * forth(rest[0]) + 2 * self.second[1] * forth(rest[1]) + self.second[2] * forth(rest[2]))

    def settle(self, w, rest, slack, steps, pace):
        """w (Fourier) after steps steps."""
        v, load = np.zeros_like(w), self.creased(rest)
        for _ in range(steps):
            wx, wy = back(self.dx * w), back(self.dy * w)
            sxx, sxy, syy = self.stress(wx, wy, slack)
            pull = self.dx * forth(sxx * wx + sxy * wy) + self.dy * forth(sxy * wx + syy * wy) - self.stiff * w + load
            slope = float((wx * wx + wy * wy).max())
            v = F32(0.9) * v + self.inside * pull / (1 / pace + self.stiff + max(0.005, slope) * self.k2)
            w = w + v
        return w


def _box(a, n):
    q = len(a) // n
    return a.reshape(n, q, n, q).mean((1, 3)).astype(F32)


def finer(w, n: int):
    """Fourier coefficients of a field on a grid of n x n points, n at least as many as before."""
    m = len(w) // 2
    out = np.zeros((n, n // 2 + 1), np.complex64)
    out[:m, :m], out[-m + 1:, :m] = w[:m, :m], w[-m + 1:, :m]
    return out * F32(n / len(w))


def settle(rest, slack, start, thick, bed, pace=400.0, steps=(600, 400, 200)):
    """Height of the sheet on the grid of its inputs (n x n, halved for every step count but the last). rest (the curvature it was creased to) and slack: three
    fields each (xx, xy, yy); start: the uneven sheet it starts from. Tile widths."""
    n, w = len(start), None
    first = n >> (len(steps) - 1)
    for m, count in zip((first << i for i in range(len(steps))), steps):
        s = Sheet(m, thick, bed)
        rest_m = [s.soft(a) for a in rest]
        w = (forth(_box(start, m)) + s.creased(rest_m) / np.maximum(s.stiff, 1e-12)).astype(np.complex64) if w is None else finer(w, m)
        w = s.settle(w, rest_m, [_box(a, m) for a in slack], count, pace)
    return back(w)


def spline(a):
    """Coefficients of the cubic B-spline through the n x n values a (periodic): smooth to the second derivative."""
    k = 2 * np.pi * np.fft.fftfreq(len(a))
    b = (4 + 2 * np.cos(k)) / 6
    return back(forth(a) / b[:, None] / b[None, : len(a) // 2 + 1]).astype(F32)


def weights(t):
    """Of the four nearest coefficients (noise_bspline_w in the shader)."""
    one, u, sixth = F32(1), F32(1) - t, F32(1 / 6)
    t2, t3 = t * t, t * t * t
    return u * u * u * sixth, (F32(3) * t3 - F32(6) * t2 + F32(4)) * sixth, ((F32(3) * t2 - F32(3) * t3) + (F32(3) * t + one)) * sixth, t3 * sixth


def read(coef, u, v):
    """The spline at tile coordinates u, v (value j of the grid lies at (j + 0.5) / n)."""
    n = len(coef)
    x, y = (u * F32(n) - F32(0.5)).astype(F32), (v * F32(n) - F32(0.5)).astype(F32)
    i, j = np.floor(x), np.floor(y)
    a, b = weights((x - i).astype(F32)), weights((y - j).astype(F32))
    i, j, out = i.astype(np.int64), j.astype(np.int64), np.zeros(np.broadcast(u, v).shape, F32)
    for q in range(4):
        row = np.zeros(out.shape, F32)
        for p in range(4):
            row = row + a[p] * coef[(j + q - 1) % n, (i + p - 1) % n]
        out = out + b[q] * row
    return out.astype(F32)
