"""Farm fences and wire netting on wooden posts: woven field fence, hexagonal netting, barbed wire. Centimetres inside, x along the fence, z up, the
front looks towards -y; the wires hang on the front of the posts."""

from __future__ import annotations

import numpy as np

from patina.model.fabric import Net, grime
from patina.model.looks import look
from patina.model.registry import builder, choice, num, whole
from patina.model.solid import Solid, along, noise, unit
from patina.model.wire import AGE, STRIP, X, Z, _aged, barbs, strand

look("post_wood", "peeled softwood, decades outdoors: silver-grey fibres, drying checks, knots", (0.45, 0.9), "across: once round the post; down: along the grain")
look("post_end", "the sawn end of the same post: year rings, open cracks", (0.15, 0.15), "the heart near the middle")

POSTS = choice("both", ("both", "left", "right", "none"), "which posts are part of it")
FRONT = np.array([0.0, -1.0, 0.0])


def _log(wood, end, x, radius, top, seed, rounds=30):
    """A peeled log in the ground: not quite round, tapering, a little crooked, two drying checks, a worn top."""
    rng = np.random.default_rng(seed)
    n1, n2, r0 = noise(seed + 21, 7, 13, 37), noise(seed + 23, 7, 4.6, 11.5), radius
    checks = [(rng.uniform(0, 2 * np.pi), rng.uniform(0.05, 0.3) * top, rng.uniform(0.8, 1.05) * top, rng.uniform(0.13, 0.2)) for _ in range(2)]
    a = np.concatenate([np.linspace(0, 2 * np.pi, rounds + 1)[:-1]] + [c + np.array([-0.16, -0.05, 0, 0.05, 0.16]) for c, *_ in checks]) % (2 * np.pi)
    a = np.unique(np.r_[0.0, a[a < 2 * np.pi - 0.02]])
    a = np.r_[a[np.r_[True, np.diff(a) > 0.02]], 2 * np.pi]
    worn = 0.7 * r0
    h = np.r_[np.linspace(-7, top - worn - 3, max(6, int(top / 6))), top - worn, top - 0.45 * worn, top - 0.15 * worn, top]
    A, H = np.meshgrid(a, h)
    R = r0 - 0.0035 * H + 0.032 * r0 * n1(1.1 * r0 * np.cos(A) + 57, H * 0.35 + 1.1 * r0 * np.sin(A)) + 0.014 * r0 * n2(r0 * np.cos(A) + 43, H * 0.5 + r0 * np.sin(A))
    for c, z0, z1, d in checks:
        q = np.abs((A - c - 0.05 * np.sin(H / 19) + np.pi) % (2 * np.pi) - np.pi)
        on = np.clip((H - z0) / 20, 0, 1) * np.clip((z1 - H) / 14, 0, 1)
        R -= r0 * d * np.clip(1 - q / (0.02 + 0.07 * on), 0, 1) * on
    e = np.clip((H - top + worn) / worn, 0, 1)
    R -= 0.11 * r0 * e**2.2
    bend = rng.uniform(-1, 1, 2) * 0.05 * r0
    cx, cy = x + bend[0] * np.sin(h / 53 + rng.uniform(0, 6)), bend[1] * np.sin(h / 64 + rng.uniform(0, 6))
    slant = rng.normal(0, 0.05, 2)
    P = np.stack([cx[:, None] + R * np.cos(A), cy[:, None] + R * np.sin(A), H], 2)
    P[..., 2] += e * ((P[..., 0] - x) * slant[0] + P[..., 1] * slant[1])
    q = np.concatenate([P[:, -2:-1], P, P[:, 1:2]], 1)
    N, w = unit(np.cross(q[:, 2:] - q[:, :-2], np.gradient(P, axis=0))), len(a)
    i = (np.arange(len(h) - 1)[:, None] * w + np.arange(w - 1)).ravel()
    k = max(1, round(2 * np.pi * r0 / 45))
    long = 90 * 2 * np.pi * r0 / k / 45
    wood.put(P.reshape(-1, 3), N.reshape(-1, 3), np.stack([k * A / 2 / np.pi + 0.37 * (seed % 7), 0.1 - H / long], 2).reshape(-1, 2), np.concatenate([np.stack([i, i + 1, i + w], 1), np.stack([i + 1, i + w + 1, i + w], 1)]))
    E, n = P[-1, :-1], w - 1
    c, j = E.mean(0), np.arange(n)
    Q = np.concatenate([E] + [c + (E - c) * f + np.c_[np.zeros((n, 2)), 0.024 * r0 * n2(E[:, 0] * f * 2 + 13, E[:, 1] * f * 2)] for f in (0.8, 0.45)] + [c[None] + [0, 0, 0.02 * r0]])
    T = [np.stack([3 * 0 + 2 * n + j, 2 * n + (j + 1) % n, 0 * j + 3 * n], 1)]
    for k in range(2):
        u, v = k * n, (k + 1) * n
        T += [np.stack([u + j, u + (j + 1) % n, v + j], 1), np.stack([u + (j + 1) % n, v + (j + 1) % n, v + j], 1)]
    end.put(Q, np.tile(unit(np.array([-slant[0], -slant[1], 1.0])), (len(Q), 1)), 0.5 + (Q[:, :2] - c[:2]) / max(15, 2.1 * r0), np.concatenate(T))


def _staple(m, c, way, out, size, high, rng):
    """A staple over a wire at c that runs along ``way``: its legs in the wood behind, its back ``high`` in front of the wood."""
    way, out = unit(way), unit(out)
    a = rng.normal(0, 0.22)
    s = unit(np.cross(out, way)) * np.cos(a) + way * np.sin(a)
    P = np.array([c - s * size - out * 1.4, c - s * size + out * (high - 0.18), c - s * 0.6 * size + out * high, c + s * 0.6 * size + out * high, c + s * size + out * (high - 0.18), c + s * size - out * 1.4])
    m.tube(P, way, 0.13, along(P) / STRIP + rng.uniform(0, 1), 0.72, 2 * np.pi * 0.13 / STRIP, 5, (None, None))


def _wood(seed, width, posts, radius, top, detail):
    dust = grime(seed + 51)
    wood, end = Solid("post_wood", "posts", dust), Solid("post_end", "post tops", dust)
    for k, (x, have) in enumerate(((0.0, posts in ("both", "left")), (width, posts in ("both", "right")))):
        if have:
            _log(wood, end, x, radius, top, seed + 2 + k, max(12, int(round(30 * min(1.5, detail**0.5)))))
    return wood, end


def _done(solids, width):
    out = [s.piece(0.01) for s in solids if s.n]
    for p in out:
        p.P += np.array([-width / 200, 0, 0])
    return out


@builder("field_fence", group="fences and nets", doc="""Woven field fence on wooden posts, as round pastures: line wires, closer together at the bottom, between them short upright wires, each wrapped
         round the wire below and hooked over the one above. Put panels side by side with posts="left" and close the row with one that has both.""",
         settings=dict(
             width=num(3.5, 0.8, 12.0, "m", "from the middle of one post to the middle of the next"),
             height=num(1.2, 0.4, 3.0, "m", "of the uppermost line wire"),
             rows=whole(9, 3, 28, "line wires"),
             spacing=num(15, 4, 60, "cm", "from one upright wire to the next"),
             wire=num(2.8, 1.5, 6.0, "mm", "thickness of the line wires"),
             age=AGE,
             rust=num(0.55, 0.0, 1.0, "share", "how far the rust has come on the wire"),
             slack=num(0.5, 0.0, 1.0, "share", "how loosely it hangs"),
             pushed=num(0.0, -40.0, 40.0, "cm", "its lower half is pushed out to the front (or the back: below 0)"),
             broken=whole(0, 0, 80, "broken wires; about every sixth is a line wire that springs back"),
             posts=POSTS,
             post=num(14, 6, 30, "cm", "thickness of the posts"),
             barbed=whole(0, 0, 3, "strands of barbed wire above it"),
         ), example='field_fence(width=3.5, height=1.2, broken=6)')
def field_fence(width, height, rows, spacing, wire, age, rust, slack, pushed, broken, posts, post, barbed, seed, detail):
    W, H, rl = width * 100, height * 100, wire / 20
    rs, rng, name = 0.8 * rl, np.random.default_rng(seed + 12), lambda n: _aged(n, age)
    wr = Solid(name("fence_wire"), "wire", grime(seed + 51), hooks=0)
    sides, rp = max(4, int(round(5 * detail**0.5))), post / 2
    wood, end = _wood(seed, W, posts, rp, H + 14 * barbed + max(8.0, 0.9 * post), detail)
    y = -(rp + rl + 0.05)
    net = Net(W, H, y, 1.2 * slack, None, seed)
    if pushed:
        net.push(0.5 * W, 0.3 * H, -pushed, 0.36 * min(W, 2 * H))
        net.settle()
    gaps = np.linspace(1.0, 1.9, rows - 1)
    low = min(6.0, 0.08 * H)
    zs = low + (H - low) * np.r_[0, np.cumsum(gaps)] / gaps.sum()
    n = max(2, int(round(W / spacing)))
    xs = np.r_[0, (np.arange(n) + 0.5) / n * W, W]                           # the uprights stand between the posts, half a step from them
    f1, f2, f3 = noise(seed + 31, 8, 20, 57), noise(seed + 33, 8, 13, 31), noise(seed + 35, 6, 50, 220)
    G = np.empty((rows, len(xs), 3))
    for i, z in enumerate(zs):
        free = np.clip(np.minimum(xs, W - xs) / 30, 0, 1) * (0.3 + 0.7 * slack)
        G[i] = net.at(xs, np.full(len(xs), z), 0.0, True)[0] + np.stack([(0.6 * f1(xs + 85, z) + rng.normal(0, 0.1, len(xs))) * free, (0.7 * f2(xs, z) + rng.normal(0, 0.14, len(xs))) * free,
                                                                       (0.5 * f1(xs, z * 1.3 + 130) + rng.normal(0, 0.07, len(xs)) - 0.9 * slack * np.sin(np.pi * xs / W)) * free], 1)
    level = lambda P, k: float(np.clip(0.12 + rust * 0.85 - 0.3 * P[2] / 150 + 0.12 * f3(P[0], P[2] * 3 + 40 * k), 0.05, 0.92))  # noqa: E731
    lines = min(broken // 6 + (broken % 6 > 3), max(0, rows - 2))
    snapped = {int(i): int(rng.integers(1, n)) for i in rng.permutation(np.arange(1, rows - 1))[:lines]}
    torn = {(int(rng.integers(0, rows - 1)), int(rng.integers(1, n + 1))): rng.uniform(0.25, 0.75) for _ in range(broken - lines)}
    around = 2 * np.pi * rl / STRIP
    cut = (np.array([0.3, 0.9]), np.array([0.6, 0.9]), STRIP)

    def line(q, i):
        q = np.asarray(q)
        fine = [q[0]]
        for a, b in zip(q, q[1:]):                       # a wire is never quite straight between two knots
            k = max(1, int(round(np.linalg.norm(b - a) / 11)))
            t = np.arange(1, k + 1)[:, None] / k
            fine += list(a + (b - a) * t + np.stack([0 * t[:, 0], 0.25 * f2(a[0] + 30 * t[:, 0], 200 + 9 * i), 0.2 * f2(a[0] + 30 * t[:, 0], 400 + 9 * i)], 1) * (4 * t * (1 - t)) * slack)
        q = np.array(fine)
        wr.tube(q, Z, rl, along(q) / STRIP + i * 0.37, np.array([level(p, i) for p in q]), around, sides, (0, 0), 0.4, cut=cut)
    for i in range(rows):
        if i not in snapped:
            line(G[i], i)
            continue
        j = snapped[i]
        for q, s in ((G[i, :j + 1], 1), (G[i, j + 1:][::-1], -1)):           # the ends spring back and curl
            d, long = unit(q[-1] - q[-2]), rng.uniform(0.2, 0.42) * spacing
            curl = rng.uniform(1.2, 2.4)
            t = np.linspace(0.12, 1, 8)[:, None]
            line(np.concatenate([q, q[-1] + d * long * np.sin(curl * t) / curl + FRONT * long * 0.35 * t**2 - Z * long * (1 - np.cos(curl * t)) / curl]), i + 0.5 * (s < 0))

    def helix(c, t, th, side, step):                     # turns round a line wire; th = angles, side = which way along it they move
        t = unit(t)
        z = unit(Z - (Z @ t) * t)
        y = np.cross(z, t)
        y = y * (1 if y @ FRONT > 0 else -1)
        return [c + (rl + rs * 0.93) * (np.cos(a) * z + np.sin(a) * y) + t * side * (abs(a - th[0]) / 2 / np.pi * step) for a in th]
    turn = np.radians(90 + 66 * np.arange(6)) if detail > 0.4 else np.radians(90 + 110 * np.arange(4))
    ends = lambda v: (np.array([0.3, 0.8]), np.array([0.55, 0.85]), STRIP)  # noqa: E731
    for i in range(rows - 1):
        for j in range(1, n + 1):
            c0, c1 = G[i, j], G[i + 1, j]
            t0, t1 = G[i, j + 1] - G[i, j - 1], G[i + 1, j + 1] - G[i + 1, j - 1]
            v = min(0.95, level(c0, i) + 0.04 + 0.05 * np.sin(j * 2.1))
            lo = np.array(helix(c0 + unit(t0) * 1.4 * rs, t0, turn, 1, rs * 2.15))                         # comes down in front, one and a half turns
            hi = np.array(helix(c1 - unit(t1) * 0.9 * rs, t1, np.radians([400, 330, 270]), -1, rs * 2.1))     # hooked over the wire above, goes down behind it
            mid = (hi[-1] + lo[0]) / 2 + np.array([rng.normal(0, 0.12), rng.normal(0, 0.12), 0]) * min(1, slack + 0.2)
            pieces = [np.concatenate([hi, [mid], lo])]
            if (i, j) in torn:
                a, b, d = lo[0], hi[-1], np.array([rng.normal(0, 0.8), -rng.uniform(0.6, 2.2), 0])
                stop = a + (b - a) * torn[i, j]
                pieces = [np.concatenate([hi, [b + (stop - b) * 0.45 - d * 0.3, stop - d * 1.1 + Z * 0.6]]), np.concatenate([[stop + d - Z * 0.3, (a + stop) / 2 + d * 0.35], lo])]
            for P in pieces:
                wr.tube(P, X, rs, along(P) / STRIP + i * 0.37 + j * 0.21, v, 2 * np.pi * rs / STRIP, 4, (0, 0), cut=ends(v))
    for k, x in enumerate((0.0, W)):                     # staples, every wire but a few that have come out
        if posts not in ("both", ("left", "right")[k]):
            continue
        for i, z in enumerate(zs):
            if rng.random() > 0.1:
                p = np.array([x, y, G[i, 0 if k == 0 else -1, 2]])
                _staple(wr, p - FRONT * rl, X, FRONT, 0.42, 2 * rl + 0.16, rng)
        for q in range(barbed):
            _staple(wr, np.array([x, y + rl, H + 14 * (q + 1)]), X, FRONT, 0.62, 0.75, rng)
    for q in range(barbed):
        A = np.array([0.0, y - 0.25, H + 14 * (q + 1)])
        strand(wr, A, A + X * W, rng.uniform(0.5, 2.0) + 3 * slack, 0.3 + 0.5 * rust, rng, max(4, sides - 1), 12.5)
    return _done((wood, end, wr), W)


@builder("barbed_fence", group="fences and nets", doc="""Strands of barbed wire on wooden posts. Broken strands hang from both posts down to the ground. Put panels side by side with posts="left" and close the row with one that has both.""",
         settings=dict(
             width=num(3.5, 0.8, 12.0, "m", "from the middle of one post to the middle of the next"),
             height=num(1.2, 0.3, 3.0, "m", "of the uppermost strand"),
             strands=whole(4, 1, 10, "strands"),
             age=AGE,
             rust=num(0.6, 0.0, 1.0, "share", "how far the rust has come on the wire"),
             slack=num(0.5, 0.0, 1.0, "share", "how far the strands sag"),
             broken=whole(0, 0, 10, "strands that are broken"),
             barb=num(11, 5, 30, "cm", "from one set of barbs to the next"),
             posts=POSTS,
             post=num(13, 6, 30, "cm", "thickness of the posts"),
         ), example='barbed_fence(width=3.5, strands=4, broken=1)')
def barbed_fence(width, height, strands, age, rust, slack, broken, barb, posts, post, seed, detail):
    W, H, rp, _wire = width * 100, height * 100, post / 2, 0.25
    rng, wr = np.random.default_rng(seed + 17), Solid(_aged("fence_wire", age), "wire", grime(seed + 51), hooks=0)
    wood, end = _wood(seed + 40, W, posts, rp, H + max(8.0, 0.9 * post), detail)
    y, sides = -(rp + 0.25), max(4, int(round(5 * detail**0.5)))
    zs = np.linspace(H / strands * 0.9, H, strands) if strands > 1 else np.array([H])
    gone = set(rng.permutation(strands)[:broken].tolist())
    for q, z in enumerate(zs):
        A, level = np.array([0.0, y, z]), float(np.clip(0.1 + 0.75 * rust - 0.12 * z / 150, 0.05, 0.9))
        if q not in gone:
            strand(wr, A, A + X * W, 1.0 + 9 * slack * rng.uniform(0.5, 1.2) * (W / 350) ** 2, level, rng, sides, barb)
        else:                                            # from both posts it falls to the ground and lies there
            where, wave = rng.uniform(0.3, 0.7), noise(seed + 60 + q, 6, 25, 90)
            for s, x, share in ((1, 0.0, where), (-1, W, 1 - where)):
                fall, reach = max(8.0, rng.uniform(0.45, 0.8) * z), max(0.55 * share * W, 0.9 * z)
                d = np.linspace(0, reach, max(12, int((reach + z) / 0.9)))
                f = np.clip(d / fall, 0, 1)
                P = np.stack([x + s * d, y - 9 * f**2 + 6 * wave(d, 0) * np.clip(d / fall - 0.6, 0, 1), 0.35 + (z - 0.35) * (1 - f) ** 1.8 + np.abs(1.6 * wave(d, 70)) * np.clip(d / fall - 0.8, 0, 1)], 1)
                k = along(P)                             # points 1 cm apart, a last curl upwards
                P = np.stack([np.interp(np.linspace(0, k[-1], max(12, int(k[-1] / 0.95))), k, P[:, i]) for i in range(3)], 1)
                c = np.clip(1 - (along(P)[-1] - along(P)) / 16, 0, 1) ** 2
                P += np.stack([-s * 5 * c, -2 * c, rng.uniform(3, 8) * c], 1)
                barbs(wr, P, level + 0.05, rng, sides, barb)
        for k, x in enumerate((0.0, W)):
            if posts in ("both", ("left", "right")[k]):
                _staple(wr, np.array([x, y + 0.25, z]), X, FRONT, 0.62, 0.75, rng)
    return _done((wood, end, wr), W)


@builder("chicken_wire", group="fences and nets", doc="""Hexagonal wire netting: two wires twisted round each other between every two cells, then each goes its own way; a straight wire along the upper and lower edge.
         Between wooden posts, or with posts="none" as a bare sheet to put into a frame or to lay down (rotate it by 90 degrees round x).""",
         settings=dict(
             width=num(2.0, 0.2, 8.0, "m", "from the middle of one post to the middle of the next"),
             height=num(1.0, 0.2, 3.0, "m", "of its upper edge"),
             opening=num(5.0, 1.3, 15.0, "cm", "width of a cell; small ones cost many triangles (2.5 cm: four times as many as 5)"),
             wire=num(1.4, 0.5, 4.0, "mm", "thickness of the wires"),
             age=AGE,
             rust=num(0.6, 0.0, 1.0, "share", "how far the rust has come on the wire"),
             slack=num(0.5, 0.0, 1.0, "share", "how loosely it hangs"),
             pushed=num(0.0, -30.0, 30.0, "cm", "its middle is pushed out to the front (or the back: below 0)"),
             torn=num(0.0, 0.0, 1.0, "share", "size of a hole in it, its wires end loose there"),
             posts=POSTS,
             post=num(8, 4, 30, "cm", "thickness of the posts"),
         ), example='chicken_wire(width=2, height=1, torn=0.4)')
def chicken_wire(width, height, opening, wire, age, rust, slack, pushed, torn, posts, post, seed, detail):
    W, H, r = width * 100, height * 100, wire / 20
    rng = np.random.default_rng(seed + 21)
    wr = Solid(_aged("fence_wire", age), "wire", grime(seed + 51), hooks=0)
    rp = post / 2
    wood, end = _wood(seed + 80, W, posts, rp, H + max(6.0, 0.9 * post), detail)
    y, low = -(rp + 2.2 * r) if posts != "none" else 0.0, min(2.0, 0.05 * H)
    net = Net(W, H, y, 1.5 * slack, None, seed)
    if pushed:
        net.push(0.5 * W, 0.45 * H, -pushed, 0.4 * min(W, H))
        net.settle()
    nj = max(2, int(round((H - low) / (0.87 * opening))) - 1)
    dz = (H - low) / (nj + 1)
    ni = max(2, int(round(W / opening)))
    dx, tw = W / ni, 0.23 * dz
    f1, f2, f3 = noise(seed + 41, 8, 13, 37), noise(seed + 43, 8, 0.12 * W + 9, 0.4 * W + 30), noise(seed + 45, 6, 40, 160)
    own = rng.normal(0, 0.05, (nj + 2, ni + 4, 2))                           # no two cells alike

    def place(q):
        q = np.asarray(q, float)
        held = np.clip(np.minimum(q[..., 1] - low, H - q[..., 1]) / (2 * dz), 0, 1)
        side = np.clip(np.minimum(q[..., 0], W - q[..., 0]) / 8, 0, 1)
        a = q[..., 0] + 0.10 * dx * f1(q[..., 0], q[..., 1]) * held * side
        P, N = net.at(a, q[..., 1] + 0.08 * dz * f1(q[..., 1] + 70, q[..., 0]) * held, 0.0, True)
        return P + N * ((0.5 * f1(q[..., 0] + 200, q[..., 1]) + 0.7 * f2(q[..., 0], q[..., 1])) * slack * held * side)[..., None]
    cell = lambda i, j: np.array([(i + 0.5 * (j % 2)) * dx, low + (j + 1) * dz])  # noqa: E731
    leg = lambda i, j, e, s: (i + (s > 0) - (1 if j % 2 == 0 else 0), j + e)  # noqa: E731         the twist at the other end of the leg that leaves (i, j) up or down (e) to the side s
    keep = {(i, j) for j in range(nj) for i in range(ni + 1) if cell(i, j)[0] <= W + 0.01}
    if torn:
        c, big = np.array([rng.uniform(0.35, 0.65) * W, rng.uniform(0.35, 0.65) * H]), torn * 0.33 * min(W, H)
        rim = noise(seed + 47, 5, 0.5, 2.0)
        for k in list(keep):
            d = cell(*k) - c
            if np.hypot(d[0], d[1] * 0.8) < big * (1 + 0.35 * rim(np.arctan2(d[1], d[0]), 0)):
                keep.discard(k)
        while True:                                      # a twist that hangs on one leg only falls off
            weak = [k for k in keep if sum((o := leg(*k, e, s)) in keep or not 0 <= o[1] < nj for e in (-1, 1) for s in (-1, 1)) < 2 and dx < cell(*k)[0] < W - dx]
            if not weak:
                break
            keep -= set(weak)
    rings, sides = (7, 4) if detail >= 0.7 else (5, 3)
    if detail >= 1.8:
        rings, sides = 11, 6
    around, cut = 2 * np.pi * r / STRIP, (np.array([0.3, 0.8]), np.array([0.55, 0.85]), STRIP)
    level = lambda P: float(np.clip(0.12 + 0.8 * rust - 0.15 * P[2] / 100 + 0.13 * f3(P[0], P[2]) + rng.normal(0, 0.05), 0.05, 0.93))  # noqa: E731
    edge = {}
    for e, z in ((-1, low), (1, H)):                     # the straight wires along both edges
        t = np.linspace(0, W, max(4, int(W / dx)) + 1)
        P = place(np.stack([t, np.full(len(t), z)], 1))
        wr.tube(P, Z, 1.15 * r, along(P) / STRIP, np.array([level(p) for p in P]), 1.15 * around, sides + 1, (0, 0), cut=cut)
        edge[e] = P
    on = lambda e, x: np.array([np.interp(x, np.linspace(0, W, len(edge[e])), edge[e][:, i]) for i in range(3)])  # noqa: E731
    t, cells = np.linspace(-1, 1, rings), sorted(keep)
    wish, legs = np.empty((len(cells), 4, 2)), np.zeros((len(cells), 4), int)             # every leg's own aim, all placed in one go
    mid = np.array([cell(i, j) + own[j, i] * (dx, dz) for i, j in cells])
    for q, (i, j) in enumerate(cells):
        for k, (s, e) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
            si, up = s if e < 0 else -s, np.array([0, e * tw])
            o, near = leg(i, j, e, si), cell(i, j) + up
            if o in keep:                                # the two halves of a leg meet in the middle
                wish[q, k] = (mid[q] + cell(*o) + own[o[1], o[0]] * (dx, dz)) / 2
            elif not 0 <= o[1] < nj and 0 < near[0] + si * dx / 2 < W:
                legs[q, k], wish[q, k] = 1, near
            else:
                legs[q, k], wish[q, k] = 2, near + np.array([si * dx / 2, e * (dz - 2 * tw)]) * (1.0 if dx < near[0] < W - dx else 0.5)
    aim, lines = place(wish), place(mid[:, None] + np.stack([0 * t, t * tw], 1))
    sideways = place(mid + np.array([0.1 * dx, 0])) - place(mid - np.array([0.1 * dx, 0]))
    for q, (i, j) in enumerate(cells):
        A, side = lines[q], sideways[q]
        ax = unit(np.gradient(A, axis=0))
        U = unit(side - (ax @ side)[:, None] * ax)
        V, th, v = np.cross(ax, U), np.pi * 3 * (t + 1) / 2 + rng.normal(0, 0.25), level(A[0])
        for s in (-1, 1):
            C, ends = A + (U * np.cos(th)[:, None] + V * np.sin(th)[:, None]) * s * r * 1.04, []
            for e, si, own_end in ((-1, s, C[0]), (1, -s, C[-1])):                    # one and a half turns: in from one side, out to the other
                k, x = (s > 0) * 2 + (e > 0), cell(i, j)[0]
                p = aim[q, k]
                if legs[q, k] == 0:                      # the two halves of a leg reach into each other
                    ends.append((np.array([p + unit(p - own_end) * 0.6 * r]), None))
                elif legs[q, k] == 1:                    # once round the straight wire of the edge
                    p = on(e, x + si * dx * 0.5)
                    g = unit(p - own_end)
                    f = unit(np.cross(X, g))
                    R, b = 2.05 * r, np.radians([180, 110, 30, -60, -150])
                    ends.append((np.array([p + (g * np.cos(w) + f * np.sin(w)) * R - X * si * (2.3 * r * h / 4 + 1.2 * r) for h, w in enumerate(b)]), 0.0))
                else:                                    # torn or cut: the end stands off or curls
                    inside = dx < x < W - dx
                    d = (p - own_end) * rng.uniform(0.35, 1.0)
                    w = np.array([rng.normal(0, 0.3), -rng.uniform(-0.2, 0.7), rng.normal(0, 0.3)]) * np.linalg.norm(d) * (1.0 if inside else 0.15)
                    g = np.array([0.45, 0.8, 1.0])[:, None]
                    ends.append((own_end + d * g + w * g**2.2, 0.3))
            P = np.concatenate([ends[0][0][::-1], C, ends[1][0]])
            wr.tube(P, U[0], r, along(P) / STRIP + (i + j * 3) / 4 + 0.13 * s, v, around, sides, (ends[0][1], ends[1][1]), cut=cut)
    for k, x in enumerate((0.0, W)):                     # staples over the twists on the posts
        if posts in ("both", ("left", "right")[k]):
            for j in range(0, nj, max(1, int(round(17 / (2 * dz))) * 2)):
                near = min((q for q in keep if q[1] == j), key=lambda q: abs(cell(*q)[0] - x), default=None)
                if near and abs(cell(*near)[0] - x) < 0.6 * rp:
                    p = place(cell(*near))
                    _staple(wr, np.array([p[0], y + 2.2 * r, p[2]]), Z, FRONT, 0.5, 4.4 * r + 0.2, rng)
    return _done((wood, end, wr), W)


__all__ = []
