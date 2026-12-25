"""numpy reference for recess (patina/tex/wgsl/pattern/recess.wgsl): openings cut into a wall, or parts that stand out.

Every listed place (in every cell of ``repeat``) gets one shape, measured as a signed distance in texels: a rectangle, a
rectangle with an arched head (a circle through the corners, ``rise`` high) or an ellipse. ``uneven`` makes each copy its
own: size, place, a small turn, sides that lean, and a slow wobble of the edge (gradient noise about a third of the shape
across, 5 octaves), so jambs are laid stone and not a ruler. A band or pillar across the whole tile neither turns nor leans, so it
meets itself at the border. The nearest shape wins.

depth = how far into the opening, over ``reveal`` (0 on the face, 1 at the back: subtract it for a window, add it for a
pillar). mask = the opening, one texel soft. surround = the band around it. sill = the ledge under it, a little wider.

The arris is broken: bites, chips and stretches rubbed round (``wear``) come off the wall round an opening, or off the part itself where
it stands out (``raised``); the other end of the slope stays as it is.

With ``stones`` the band and the sill are cut stones of about that length, laid the way masons do it: wedges round an arch with one in the
middle on top, long and short stones by turns up the sides, a lintel of one or three pieces, a sill of a few long ones; every cut is a little
off. Without a band the part itself is a stack of stones (a pillar). block = one id per stone, on the band, the sill and round the corner down
the side walls; masonry(id=block) gives them joints, worn edges and a face. size, reveal, surround, sill and stones arrive in texels.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.fractal import noise, smooth

F32 = np.float32
U32 = np.uint32
SHAPES = ("rect", "arch", "round")


def cut(key, j, n, loose, ring):
    off = F32(loose) * (rng.u01(rng.hash2(key, np.mod(j, n).astype(U32), U32(92))) - F32(0.5))
    return (j.astype(F32) + (off if ring else np.where((j <= 0) | (j >= n), F32(0), off))).astype(F32)


def piece(key, t, n, loose, ring):
    """Which of n pieces the place t (0..n) lies in. A ring has no ends."""
    k = np.clip(np.floor(t).astype(np.int64), 0, n - 1)
    k = np.where(t < cut(key, k, n, loose, ring), k - 1, np.where(t >= cut(key, k + 1, n, loose, ring), k + 1, k))
    return np.mod(k, n) if ring else np.clip(k, 0, n - 1)


def stonework(key, ox, oy, a, b, p, loose, size):
    """(side, stone, width factor of the band) of the cut stones round one opening; see the shader."""
    L, surround, ledge = (F32(p[k]) for k in ("stones", "surround", "sill"))
    shape, rise = p["shape"], F32(p["rise"])
    rnd = lambda x: np.floor(x + F32(0.5)).astype(np.int64)                                                             # noqa: E731
    pick = lambda c, k: rng.u01(rng.hash2(key, k.astype(U32), np.asarray(c, U32)))                                      # noqa: E731
    if surround <= 0:                                          # a stack of stones, along its longer side
        up = b >= a
        n = np.clip(rnd(F32(2) * np.where(up, b, a) / L), 1, 250)
        full = np.where(up, F32(p["size"][1]) * size[1] >= size[1], F32(p["size"][0]) * size[0] >= size[0])
        at = (np.where(up, oy, ox) / np.where(up, b, a) * F32(0.5) + F32(0.5)).astype(F32)
        t = (np.where(full, at - np.floor(at), np.clip(at, 0, 1)).astype(F32) * n.astype(F32)).astype(F32)
        k = np.where(full, piece(rng.hash_seed(key, 106), t, n, loose, True), piece(rng.hash_seed(key, 106), t, n, loose, False))
        return np.full(k.shape, 6), k, np.ones(k.shape, F32)
    if shape == "round":
        n = np.clip(rnd(F32(3.1415927) * (a + b) / L), 4, 250)
        k = piece(rng.hash_seed(key, 105), (np.arctan2(ox / a, -oy / b) / F32(6.2831853) + F32(0.5)).astype(F32) * n.astype(F32), n, loose, True)
        return np.full(k.shape, 5), k, F32(0.95) + F32(0.2) * pick(105, k)
    arch = shape == "arch" and rise > 0
    r = np.minimum(rise * a, F32(1.9) * b).astype(F32) if arch else np.zeros_like(a)
    top = -b + r
    # the sides: long and short stones by turns
    sec = np.where(ox < 0, 0, 1)
    n = np.clip(rnd((b - top) / L), 1, 250)
    k = piece(rng.hash_seed(key, (100 + sec).astype(U32)), ((oy - top) / (b - top) * n.astype(F32)).astype(F32), n, loose, False)
    wide = F32(0.8) + F32(0.2) * pick(100 + sec, k) + (F32(0.3) + F32(0.5) * pick(110 + sec, k)) * ((k + sec) & 1).astype(F32)

    def put(where, code, k2, wide2):
        nonlocal sec, k, wide
        sec, k, wide = np.where(where, code, sec), np.where(where, k2, k), np.where(where, wide2, wide).astype(F32)

    if arch:                                                   # wedges, one of them on top in the middle
        R = ((a * a + r * r) / (F32(2) * r)).astype(F32)
        cy = oy - (-b + R)
        turn = np.arcsin(np.minimum(a / R, F32(1))).astype(F32)
        n = np.clip(2 * np.floor(R * turn / (F32(0.5) * L)).astype(np.int64) + 1, 3, 249)
        t = np.clip(np.arctan2(ox, -cy) / turn * F32(0.5) + F32(0.5), 0, 1).astype(F32) * n.astype(F32)
        k2 = piece(rng.hash_seed(key, 103), t, n, F32(0.6) * loose, False)
        put(oy < top, 3, k2, np.where(k2 == n // 2, F32(1.3), F32(0.95) + F32(0.2) * pick(103, k2)))
    else:
        e = a + F32(1.7) * surround
        n = np.minimum(2 * np.floor(e / (F32(2.6) * L)).astype(np.int64) + 1, 249)
        put(oy < top, 2, piece(rng.hash_seed(key, 102), ((np.clip(ox / e, -1, 1) * F32(0.5) + F32(0.5)) * n.astype(F32)).astype(F32), n, loose, False), F32(1.25))
    e = a + np.maximum(F32(0.8) * ledge, F32(1.7) * surround)
    n = np.clip(rnd(F32(2) * e / (F32(2.2) * L)), 1, 250)
    put(oy > b, 4, piece(rng.hash_seed(key, 104), ((np.clip(ox / e, -1, 1) * F32(0.5) + F32(0.5)) * n.astype(F32)).astype(F32), n, loose, False), F32(1))
    return sec, k, wide


def recess(ctx, inputs, p):
    w, h = ctx.size
    W, H = F32(w), F32(h)
    half, one = F32(0.5), F32(1)
    s = rng.hash_seed(ctx.seed, p["seed"])
    U, V = np.meshgrid(((np.arange(w, dtype=F32) + half) / W).astype(F32), ((np.arange(h, dtype=F32) + half) / H).astype(F32))
    nx, ny = (int(v) for v in p["repeat"])
    cw, ch = F32(W / F32(nx)), F32(H / F32(ny))
    sx, sy = F32(F32(p["size"][0]) * W), F32(F32(p["size"][1]) * H)
    un, reveal, surround, ledge = (F32(p[k]) for k in ("uneven", "reveal", "surround", "sill"))
    shape, rise = p["shape"], F32(p["rise"])
    big = F32(1e6)
    across, down = bool(sx >= W), bool(sy >= H)
    best = np.full(U.shape, big, F32)
    ident = np.zeros(U.shape, U32)
    lx, ly, frame, sill = (np.zeros(U.shape, F32) for _ in range(4))
    scale = np.ones(U.shape, F32)
    block = np.zeros(U.shape, U32)
    stones, loose = F32(p["stones"]), np.minimum(F32(1.4) * un, F32(0.75))
    count = len(p["positions"])
    for i, (px, py) in enumerate(p["positions"]):
        qx, qy = (U * W - F32(px) * cw).astype(F32), (V * H - F32(py) * ch).astype(F32)
        kx, ky = np.floor(qx / cw + half), np.floor(qy / ch + half)
        ox, oy = (qx - kx * cw).astype(F32), (qy - ky * ch).astype(F32)
        me = (1 + i + count * (np.mod(ky.astype(np.int64), ny) * nx + np.mod(kx.astype(np.int64), nx))).astype(U32)
        key = rng.hash_seed(s, me)

        def r(c):
            return rng.u01(rng.hash2(key, U32(c), U32(91)))

        a = (half * sx * (one + F32(0.16) * un * (r(0) - half))).astype(F32)
        b = (half * sy * (one + F32(0.10) * un * (r(1) - half))).astype(F32)
        a = np.full(U.shape, half * W, F32) if across else a
        b = np.full(U.shape, half * H, F32) if down else b
        small = np.minimum(a, b)
        ox = (ox - F32(0.12) * un * small * (r(2) - half)).astype(F32)
        oy = (oy - F32(0.12) * un * small * (r(3) - half)).astype(F32)
        turn = (F32(0.05) * un * (r(4) - half)).astype(F32) * F32(not (across or down))
        ox, oy = (ox + turn * oy).astype(F32), (oy - turn * ox).astype(F32)
        fq = np.minimum(np.maximum(np.floor(F32(1.2) * W / small + half), 1), 256).astype(np.int64)
        nk = rng.hash_seed(key, 7)
        wx, wy = np.zeros(U.shape, F32), np.zeros(U.shape, F32)
        for f in np.unique(fq):                                # the size of a copy sets its noise
            m = fq == f
            wx[m] = noise(nk[m], U[m], V[m], int(f), W, 5, 0.62)
            wy[m] = noise(rng.hash_seed(nk, 1)[m], U[m], V[m], int(f), W, 5, 0.62)
        ox, oy = (ox + F32(0.30) * un * small * wx).astype(F32), (oy + F32(0.30) * un * small * wy).astype(F32)
        ty = (oy / b).astype(F32)
        wide = one
        if stones > 0:
            sec, k, wide = stonework(key, ox, oy, a, b, p, loose, (W, H))
            name = ((me.astype(np.int64) * 8 + sec) * 256 + k + 1).astype(U32)
        lean = F32(0) if down else (F32(0.10) * un * ty).astype(F32)
        left = a * (one + lean * (r(5) - half))
        right = a * (one + lean * (r(6) - half))
        side = np.maximum(-ox - left, ox - right).astype(F32)
        foot, head = (oy - b).astype(F32), (-b - oy).astype(F32)
        if across:
            side = np.full(U.shape, -big, F32)                 # a band across the whole tile
        if down:
            foot, head = np.full(U.shape, -big, F32), np.full(U.shape, -big, F32)
        if shape == "arch" and rise > 0:
            rr = np.minimum(rise * a, F32(1.9) * b).astype(F32)
            R = ((a * a + rr * rr) / (F32(2) * rr)).astype(F32)
            above = oy < -b + rr
            arc = (np.sqrt(ox * ox + (oy - (-b + R)) ** 2) - R).astype(F32)
            head = np.where(above, arc, head).astype(F32)
            side = np.where(above, np.minimum(side, np.maximum(arc, 0)), side).astype(F32)
        d = np.maximum(side, np.maximum(head, foot)).astype(F32)
        if shape in ("rect", "arch"):
            out = np.sqrt(np.maximum(side, 0) ** 2 + np.maximum(foot, 0) ** 2).astype(F32)
            d = np.where((side > 0) & (foot > 0), out, d).astype(F32)
        else:
            d = ((np.sqrt((ox / a) ** 2 + (oy / b) ** 2) - one) * small).astype(F32)
        near = d < best
        best, ident = np.where(near, d, best).astype(F32), np.where(near, me, ident).astype(U32)
        scale = np.where(near, small, scale).astype(F32)
        if stones > 0:                                         # the stones go on round the corner, down the side walls
            block = np.where(near, name, block).astype(U32)
        lx = np.where(near, np.clip(half + half * ox / a, 0, 1), lx).astype(F32)
        ly = np.where(near, np.clip(half + half * ty, 0, 1), ly).astype(F32)
        if surround > 0:
            edge = surround * wide * (one + half * un * wx)
            here = np.clip(half + edge - d, 0, 1).astype(F32)
            under = (oy > b) & bool(stones > 0 and ledge > 0 and shape != "round")                   # the sill lies there
            here = np.where(under, F32(0), here).astype(F32)
            frame = np.maximum(frame, here).astype(F32)
        if ledge > 0:
            low = b + surround if shape == "round" and stones > 0 else b                          # under the ring
            y = np.abs(oy - low - half * ledge) - half * ledge
            x = np.abs(ox) - a - np.maximum(F32(0.8) * ledge, F32(1.55) * surround if stones > 0 and shape != "round" else F32(0))
            here = np.clip(half - np.maximum(x, y), 0, 1).astype(F32)
            sill = np.maximum(sill, here).astype(F32)
    reveal, wear, raised = max(reveal, one), F32(p["wear"]), bool(p["raised"])
    # the arris: bites, chips and stretches rubbed round
    c = (F32(0.08) * scale).astype(F32)
    cells = np.clip(np.floor(W / (F32(2.5) * c) + half), 1, 256).astype(np.int64)
    km = rng.hash_seed(rng.hash_seed(s, 8), ident)

    def broken(k, div, octaves, gain):
        out = np.zeros(U.shape, F32)
        for f in np.unique(cells):
            m = cells == f
            out[m] = noise(rng.hash_seed(km, k)[m], U[m], V[m], max(int(f) // div, 1), W, octaves, gain)
        return out

    along = smooth(-0.10, 0.25, broken(1, 4, 2, 0.55))
    chip = np.maximum(broken(2, 2, 4, 0.55) - (F32(0.36) - F32(0.24) * wear), 0).astype(F32)
    loss = (min(F32(4) * wear, one) * c * np.maximum(
        (F32(0.08) + (F32(0.35) + F32(0.85) * along) * F32(2.6) * wear) * np.abs(broken(3, 1, 5, 0.55))
        - (F32(0.06) + F32(0.26) * wear) * broken(4, 1, 8, 0.7) + F32(9) * chip, 0)).astype(F32)
    drawn = best
    if stones > 0:                                             # every stone was set by hand, none quite in line with the next
        kb = rng.hash2(km, block, U32(5))
        turned = np.zeros(U.shape, F32)
        for f in np.unique(cells):
            m = cells == f
            turned[m] = noise(kb[m], U[m], V[m], max(int(f) // 4, 1), W, 2, 0.4)
        best = (best + un * c * (F32(1.6) * (rng.u01(rng.hash2(kb, U32(0), U32(0))) - half) + F32(0.8) * turned)).astype(F32)
    t0 = np.clip(-best / reveal, 0, 1).astype(F32)
    best = (best + loss * t0 if raised else best - loss * (one - t0)).astype(F32)
    inside = np.clip(half - best, 0, 1).astype(F32)
    soft = (wear * (F32(0.03) + F32(0.45) * along) * np.minimum(c / reveal, one) + F32(1e-4)).astype(F32)
    t = (-best / reveal).astype(F32)
    t = one - t if raised else t
    t = np.where(t < -soft, F32(0), np.where(t < soft, (t + soft) * (t + soft) / (F32(4) * soft), t)).astype(F32)
    depth = np.clip(one - t if raised else t, 0, 1).astype(F32)
    on = inside > 0
    piece_on = ((np.maximum(frame, sill) > 0) | (np.minimum(best, drawn) < half)) & ((best > F32(-1.3) * reveal) | (surround <= 0))
    return {"depth": depth, "mask": inside,
            "surround": (frame * (one - sill) * (one - inside)).astype(F32), "sill": (sill * (one - inside)).astype(F32),
            "block": np.where(piece_on, block, U32(0)).astype(U32),
            "id": np.where(on, ident, U32(0)).astype(U32), "uv": np.stack([lx * on, ly * on], -1).astype(F32)}
