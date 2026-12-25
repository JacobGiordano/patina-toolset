"""How a net hangs: the surface that woven wire is laid on. Centimetres; x along the fence, z up, the front looks towards -y."""

from __future__ import annotations

import numpy as np

from patina.model.solid import noise, unit


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _smooth(P, sigma):
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    Q = np.pad(P, ((r, r), (r, r), (0, 0)), mode="reflect", reflect_type="odd")
    Q = sum(k[i] * Q[i:Q.shape[0] - 2 * r + i] for i in range(2 * r + 1))
    return sum(k[i] * Q[:, i:Q.shape[1] - 2 * r + i] for i in range(2 * r + 1))


class Net:
    """Place in space of (a, b) = centimetres along and up the net. Two sheets, left and right of a tear, that are one below its end."""

    def __init__(self, width: float, height: float, y: float, slack: float = 0.4, tear: tuple[float, float] | None = None, seed: int = 0, x0: float = 0.0):
        """y: where it hangs (the posts stand at 0, the front is -y). x0: where it begins. tear = (a, b): torn open from the top down to b."""
        self.width, self.height, self.slack, self.tear = width, height, slack, tear
        self.step = max(1.0, width / 400, height / 250)
        self.a0, self.b0 = -12.0, -20.0
        a = self.a0 + self.step * np.arange(int(np.ceil((width + 24) / self.step)) + 1)
        b = self.b0 + self.step * np.arange(int(np.ceil((height + 34) / self.step)) + 1)
        self.A, self.B = np.meshgrid(a, b)
        flat = np.stack([self.A + x0, np.full(self.A.shape, y), self.B], -1)
        self.sheets = [flat, flat.copy()]
        self.free = lambda a: np.zeros_like(np.asarray(a, float))              # 1 where the top edge has come off the rail
        self.slow, self.fine = noise(seed + 5, 7, 28, 100), noise(seed + 9, 9, 13, 26)

    def push(self, a: float, b: float, y: float, reach: float) -> None:
        """Something has leaned on it: pushed out by y around (a, b)."""
        d = np.exp(-(((self.A - a) / reach) ** 2 + ((self.B - b) / reach) ** 2))
        for P in self.sheets:
            P[..., 1] += y * d

    def ride(self, rail, y: float, z: float) -> None:
        """The top edge follows the rail: rail(x) gives the height of its middle, z how far above that the edge lies, y how far in front."""
        for P in self.sheets:
            on = (1 - self.free(self.A)) * np.exp(-(np.maximum(self.height - self.B, 0) / 32) ** 2)
            P[..., 2] += (rail(P[..., 0]) + z - self.height) * on
            P[..., 1] += (y - P[..., 1]) * on

    def peel(self, p, q, radius: float) -> None:
        """What lies above the line p to q on the left sheet is rolled over towards the front."""
        d = unit(np.array([q[0] - p[0], q[1] - p[1]]))
        n = np.array([-d[1], d[0]])
        n = n * np.sign(n[1])
        u = np.maximum((self.A - p[0]) * n[0] + (self.B - p[1]) * n[1], 0)
        a, b = self.A - u * n[0], self.B - u * n[1]
        P0 = self.base(a, b, True)
        T = unit(P0 - self.base(a - 4 * n[0], b - 4 * n[1], True))
        L = unit(self.base(a + 3 * d[0], b + 3 * d[1], True) - self.base(a - 3 * d[0], b - 3 * d[1], True))
        F = unit(np.cross(T, L))
        F = F * np.where(F[..., 1:2] > 0, -1, 1)
        w = u / radius
        self.sheets[0] = np.where((u > 0)[..., None], P0 + T * (radius * np.sin(w))[..., None] + F * (radius * (1 - np.cos(w)))[..., None], self.sheets[0])

    def settle(self, rounds: int = 400) -> None:
        """The net takes its own length again: held at both ends and where it is tied to the rail, drawn softly to the shape it was given."""
        k = max(1, int(round(6 / self.step)))
        ga, gb, h = self.A[0, ::k], self.B[::k, 0], k * self.step
        hold = np.zeros((len(gb), len(ga)))
        hold[:, (ga <= h) | (ga >= self.width - h)] = 1
        top = gb > self.height - 1.5 * h
        hold[top] = np.maximum(hold[top], (self.free(ga) < 0.02)[None])
        moves = []
        for P in self.sheets:
            G = P[::k, ::k]
            Q = G.copy()
            for _ in range(rounds):
                F, n = np.zeros_like(Q), np.full((*Q.shape[:2], 1), 1e-9)
                for dj, di, w in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 0.35), (1, -1, 0.35)):
                    lo = (slice(0, Q.shape[0] - dj), slice(max(0, -di), Q.shape[1] - max(0, di)))
                    hi = (slice(dj, Q.shape[0]), slice(max(0, di), Q.shape[1] - max(0, -di)))
                    d = Q[hi] - Q[lo]
                    e = d * (1 - h * np.hypot(dj, di) / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6)) * 0.5 * w
                    F[lo] += e
                    F[hi] -= e
                    n[lo] += w
                    n[hi] += w
                Q += (F / n * 1.4 + (G - Q) * 0.004) * (1 - hold)[..., None]
            x, y = np.clip((self.A - ga[0]) / h, 0, len(ga) - 1.001), np.clip((self.B - gb[0]) / h, 0, len(gb) - 1.001)
            i, j = x.astype(int), y.astype(int)
            u, v, D = (x - i)[..., None], (y - j)[..., None], Q - G
            moves.append((D[j, i] * (1 - u) + D[j, i + 1] * u) * (1 - v) + (D[j + 1, i] * (1 - u) + D[j + 1, i + 1] * u) * v)
        both = (moves[0] + moves[1]) / 2
        w = np.zeros_like(self.B) if self.tear is None else ease((self.B - self.tear[1] + 9) / 20)
        for s in (0, 1):
            self.sheets[s] = _smooth(self.sheets[s] + both * (1 - w[..., None]) + moves[s] * w[..., None], 2 / self.step)

    def base(self, a, b, left: bool):
        P = self.sheets[0 if left else 1]
        x = np.clip((np.asarray(a, float) - self.a0) / self.step, 0, P.shape[1] - 1.001)
        y = np.clip((np.asarray(b, float) - self.b0) / self.step, 0, P.shape[0] - 1.001)
        i, j = x.astype(int), y.astype(int)
        f, g = (x - i)[..., None], (y - j)[..., None]
        return (P[j, i] * (1 - f) + P[j, i + 1] * f) * (1 - g) + (P[j + 1, i] * (1 - f) + P[j + 1, i + 1] * f) * g

    def at(self, a, b, w, left: bool):
        """(places, normals) of points w in front of the net, with its waves: tight at its ends and at the rail."""
        a, b, w = (np.asarray(x, float) for x in np.broadcast_arrays(a, b, w))
        e = 1.5
        N = unit(np.cross(self.base(a + e, b, left) - self.base(a - e, b, left), self.base(a, b + e, left) - self.base(a, b - e, left)))
        loose = np.minimum(1, np.minimum(a, self.width - a).clip(0) / 35) * np.maximum(np.clip((self.height - 8 - b) / 35, 0, 1), self.free(a))
        return self.base(a, b, left) + N * (w + 2 * self.slack * loose * (0.8 * self.slow(a, b) + 0.17 * self.fine(a, b)))[..., None], N


def grime(seed: int = 51, own=(1.0, 1.0, 1.0), under: float = 0.0):
    """A tint by place, a stain and never shade, at most a quarter darker: dust and splashed earth towards the ground, slow lighter and darker areas.
    own: the piece's own shade. under: drops hang below, a breath of brown."""
    n, own, earth = noise(seed, 9, 36, 130), np.asarray(own, float), np.array([0.86, 0.79, 0.70])

    def f(P, N):
        h = np.maximum(P[:, 2], 0)
        k = (0.75 * np.exp(-h / 13) + 0.25 * np.exp(-h / 64))[:, None] * np.clip(0.85 + 0.25 * n(P[:, 0] + P[:, 1], P[:, 2] + 57), 0, 1)[:, None]
        low = np.clip(-N[:, 2:] - 0.1, 0, 1) * under
        c = own * (1 - k + k * earth) * (0.93 + 0.06 * n(P[:, 0] + 285, P[:, 2]))[:, None] * (1 - low + low * np.array([0.94, 0.89, 0.82]))
        return np.clip(c * np.maximum(1, 0.75 / (c @ np.array([0.2126, 0.7152, 0.0722])))[:, None], 0, 1)
    return f


__all__ = ["Net", "ease", "grime"]
