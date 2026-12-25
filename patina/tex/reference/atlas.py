"""numpy references of the atlas (wrap=False) kernels (patina/tex/wgsl/atlas/).

Each function mirrors its kernel step by step in float32 with the same tap order. Arrays follow
internals 3.4: (h, w) Gray / Id, (h, w, 4) Color / Vec3. ``isl`` is the uint32 island map (0 =
gutter). Lengths are in texels, as the kernels see them; ``density`` is ctx.texel_density.

Used by tests/test_atlas.py (GPU vs numpy on synthetic atlases) and by the hidden nodes'
``reference=`` hooks (which, without islands, are the identity / a flat normal).
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference.jfa import jfa_steps

F32 = np.float32
BIG = 2147483647


def _as4(a):
    a = np.asarray(a, dtype=F32)
    return a[..., None] if a.ndim == 2 else a


def _back(a, like):
    return a[..., 0] if np.asarray(like).ndim == 2 else a


def isl_at(isl, yy, xx):
    """Island at integer coordinates (arrays), 0 outside."""
    h, w = isl.shape
    inside = (xx >= 0) & (yy >= 0) & (xx < w) & (yy < h)
    out = np.zeros(np.broadcast(yy, xx).shape, dtype=np.uint32)
    out[inside] = isl[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)][inside]
    return out


def load(a, yy, xx):
    """a at clamped coordinates (only read where the island test passed)."""
    h, w = a.shape[:2]
    return a[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)]


def grid(isl):
    h, w = isl.shape
    return np.mgrid[0:h, 0:w].astype(np.int64)


def bilinear(a4, isl, own, yy, xx, oy, ox):
    """atlas_bilinear: (sum of w * v over the taps on own, sum of w). a4 (h, w, c); offsets float32."""
    fy, fx = np.floor(oy).astype(F32), np.floor(ox).astype(F32)
    wy, wx = (oy - fy).astype(F32), (ox - fx).astype(F32)
    qy, qx = yy + fy.astype(np.int64), xx + fx.astype(np.int64)
    one = F32(1.0)
    taps = (((0, 0), (one - wx) * (one - wy)), ((0, 1), wx * (one - wy)),
            ((1, 0), (one - wx) * wy), ((1, 1), wx * wy))
    v = np.zeros(np.broadcast(qy, qx).shape + (a4.shape[-1],), dtype=F32)
    ws = np.zeros(np.broadcast(qy, qx).shape, dtype=F32)
    for (dy, dx), wt in taps:
        wt = np.broadcast_to(np.asarray(wt, dtype=F32), ws.shape)
        ok = isl_at(isl, qy + dy, qx + dx) == own
        val = load(a4, qy + dy, qx + dx)
        v = v + np.where(ok[..., None], wt[..., None] * val, F32(0))
        ws = ws + np.where(ok, wt, F32(0))
    return v.astype(F32), ws.astype(F32)


# --------------------------------------------------------------------------- filters


def atlas_blur_axis(x, isl, w, axis):
    a = _as4(x)
    yy, xx = grid(isl)
    own = isl
    r = (len(w) - 1) // 2
    acc = np.zeros_like(a)
    ws = np.zeros(isl.shape, F32)
    for i, k in enumerate(range(-r, r + 1)):
        qy, qx = (yy + k, xx) if axis == 1 else (yy, xx + k)
        ok = isl_at(isl, qy, qx) == own
        acc = acc + np.where(ok[..., None], F32(w[i]) * load(a, qy, qx), F32(0))
        ws = ws + np.where(ok, F32(w[i]), F32(0))
    out = np.where((own == 0)[..., None], a, acc * (F32(1) / np.where(ws > 0, ws, F32(1)))[..., None])
    return _back(out.astype(F32), x)


def atlas_blur(x, isl, sigma):
    from patina.tex.reference.blur import gaussian_weights

    w = gaussian_weights(sigma)
    return atlas_blur_axis(atlas_blur_axis(x, isl, w, 0), isl, w, 1)


def atlas_morph(x, isl, r, op):
    a = _as4(x)
    yy, xx = grid(isl)
    R = int(math.ceil(r))
    r2 = F32(r * r)
    acc = a.copy()
    fn = np.maximum if op == "max" else np.minimum
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            if F32(dx * dx + dy * dy) > r2:
                continue
            ok = isl_at(isl, yy + dy, xx + dx) == isl
            acc = np.where(ok[..., None], fn(acc, load(a, yy + dy, xx + dx)), acc)
    acc = np.where((isl == 0)[..., None], a, acc)
    return _back(acc, x)


def atlas_jfa(isl, seeds_mask, same_island):
    """Seeds (h, w, 2) float32 (x, y) or -1, as the atlas jump flood computes them."""
    h, w = isl.shape
    yy, xx = grid(isl)
    s = np.where(seeds_mask[..., None], np.stack([xx, yy], -1).astype(F32), F32(-1))
    for st in jfa_steps(max(h, w)):
        best = np.full((h, w), BIG, np.int64)
        bs = np.full((h, w, 2), -1, F32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                qy, qx = yy + dy * st, xx + dx * st
                inside = (qx >= 0) & (qy >= 0) & (qx < w) & (qy < h)
                c = load(s, qy, qx)
                ok = inside & (c[..., 0] >= 0)
                cx, cy = c[..., 0].astype(np.int64), c[..., 1].astype(np.int64)
                if same_island:
                    ok &= isl[np.clip(cy, 0, h - 1), np.clip(cx, 0, w - 1)] == isl
                d2 = (xx - cx) ** 2 + (yy - cy) ** 2
                better = ok & (d2 < best)
                best = np.where(better, d2, best)
                bs = np.where(better[..., None], c, bs)
        s = bs
    return s


def atlas_distance(mask, isl, target, density, none=1.0):
    m = np.asarray(mask, F32)
    cov = isl != 0
    seeds = cov & ((m >= 0.5) if target == "on" else ~(m >= 0.5))
    s = atlas_jfa(isl, seeds, True)
    yy, xx = grid(isl)
    d = np.sqrt(((xx - s[..., 0]) ** 2 + (yy - s[..., 1]) ** 2).astype(F32)) / F32(density)
    d = np.where(s[..., 0] >= 0, d, F32(none))
    return np.where(cov, d, F32(0)).astype(F32)


def atlas_bevel(mask, isl, width, profile):
    m = np.asarray(mask, F32)
    cov = isl != 0
    s = atlas_jfa(isl, cov & ~(m >= 0.5), True)
    yy, xx = grid(isl)
    d = np.sqrt(((xx - s[..., 0]) ** 2 + (yy - s[..., 1]) ** 2).astype(F32))
    t = np.where(s[..., 0] >= 0, np.clip((d - F32(0.5)) / F32(max(width, 1e-6)), 0, 1), F32(1)).astype(F32)
    if profile == "smooth":
        t = t * t * (F32(3) - F32(2) * t)
    elif profile == "round":
        t = np.sqrt(t * (F32(2) - t))
    return np.where(cov, t, F32(0)).astype(F32)


def atlas_fill(x, isl):
    a = np.asarray(x)
    s = atlas_jfa(isl, isl != 0, False)
    yy, xx = grid(isl)
    has = (isl == 0) & (s[..., 0] >= 0)
    qy = np.where(has, s[..., 1].astype(np.int64), yy)
    qx = np.where(has, s[..., 0].astype(np.int64), xx)
    return a[qy, qx].copy()


def atlas_directional_blur(x, isl, table):
    a = _as4(x)
    yy, xx = grid(isl)
    acc = np.zeros_like(a)
    ws = np.zeros(isl.shape, F32)
    for e in np.asarray(table, F32):
        v, w = bilinear(a, isl, isl, yy, xx, np.full(isl.shape, e[1], F32), np.full(isl.shape, e[0], F32))
        acc = acc + F32(e[2]) * v
        ws = ws + F32(e[2]) * w
    out = np.where((ws > 0)[..., None], acc * (F32(1) / np.where(ws > 0, ws, F32(1)))[..., None], a)
    out = np.where((isl == 0)[..., None], a, out)
    return _back(out.astype(F32), x)


def _hdiff(h, isl, yy, xx, ey, ex):
    own = isl
    a = isl_at(isl, yy + ey, xx + ex) == own
    b = isl_at(isl, yy - ey, xx - ex) == own
    hp, hm = load(h, yy + ey, xx + ex), load(h, yy - ey, xx - ex)
    return np.where(a & b, (hp - hm) * F32(0.5), np.where(a, hp - h, np.where(b, h - hm, F32(0)))).astype(F32)


def atlas_grad(h, isl, density):
    h = np.asarray(h, F32)
    yy, xx = grid(isl)
    g = np.stack([_hdiff(h, isl, yy, xx, 0, 1), _hdiff(h, isl, yy, xx, 1, 0)], -1) * F32(density)
    return np.where((isl != 0)[..., None], g, F32(0)).astype(F32)


def atlas_ao(height, isl, radius, density):
    from patina.tex.reference.ao import DIRECTIONS, ao_table

    h = np.asarray(height, F32)
    tab = ao_table(radius)
    yy, xx = grid(isl)
    hs = F32(density)
    occ = np.zeros_like(h)
    h4 = h[..., None]
    for ray in np.split(tab, DIRECTIONS):
        mt = np.zeros_like(h)
        alive = np.ones(h.shape, bool)
        for e in ray:
            v, w = bilinear(h4, isl, isl, yy, xx, np.full(h.shape, e[1], F32), np.full(h.shape, e[0], F32))
            alive &= w > 0
            s = v[..., 0] / np.where(w > 0, w, F32(1))
            mt = np.where(alive, np.maximum(mt, (s - h) * hs / F32(e[2])), mt)
        occ = occ + mt * mt / (F32(1) + mt * mt)
    out = F32(1) - occ / F32(8)
    return np.where(isl == 0, F32(1), out).astype(F32)


def atlas_normal(height, isl, frame_t, frame_b, normal_ws):
    """The atlas normal (atlas/normal.wgsl), float32."""
    h = np.asarray(height, F32)
    yy, xx = grid(isl)
    hu = _hdiff(h, isl, yy, xx, 0, 1)
    hv = _hdiff(h, isl, yy, xx, 1, 0)
    pu = np.asarray(frame_t, F32)[..., :3]
    pv = np.asarray(frame_b, F32)[..., :3]
    nw = np.asarray(normal_ws, F32)[..., :3]

    def dot(a, b):
        return np.sum(a * b, -1, dtype=F32)

    ln = dot(nw, nw)
    a, b, c = dot(pu, pu), dot(pu, pv), dot(pv, pv)
    det = a * c - b * b
    ok = (isl != 0) & (ln > 0) & (det > F32(1e-12) * a * c)
    sdet = np.where(ok, det, F32(1))
    al = (c * hu - b * hv) / sdet
    be = (a * hv - b * hu) / sdet
    g = al[..., None] * pu + be[..., None] * pv
    nn = nw / np.sqrt(np.where(ln > 0, ln, F32(1)))[..., None]
    t0 = pu - nn * dot(nn, pu)[..., None]
    lt = dot(t0, t0)
    ok &= lt > 0
    t = t0 / np.sqrt(np.where(lt > 0, lt, F32(1)))[..., None]
    bc = np.cross(nn, t).astype(F32)
    s = np.where(dot(bc, pv) < 0, F32(-1), F32(1))
    bb = bc * s[..., None]
    v = np.stack([-dot(g, t), -dot(g, bb), np.ones_like(al)], -1)
    v = v / np.sqrt(dot(v, v))[..., None]
    out = np.zeros(h.shape + (4,), F32)
    out[..., 2] = 1.0
    out[..., :3] = np.where(ok[..., None], v, out[..., :3])
    return out


# --------------------------------------------------------------------------- hidden-node hooks


def _islands(ctx):
    a = getattr(ctx, "atlas", None)
    return None if a is None else np.asarray(a.island_id)


def atlas_normal_node(ctx, inputs, params):
    isl = _islands(ctx)
    h = np.asarray(inputs["height"], F32)
    if isl is None:
        out = np.zeros(h.shape + (4,), F32)
        out[..., 2] = 1.0
        return {"out": out}
    return {"out": atlas_normal(h, isl, inputs["frame_t"], inputs["frame_b"], inputs["normal_ws"])}


def atlas_fill_node(ctx, inputs, params):
    isl = _islands(ctx)
    x = np.asarray(inputs["x"])
    if isl is None:
        return {"out": x.copy()}
    return {"out": atlas_fill(x, isl)}


# --------------------------------------------------------------------------- triplanar


def _tp_sample(t4, cx, cy):
    h, w = t4.shape[:2]
    fx, fy = np.floor(cx), np.floor(cy)
    tx, ty = (cx - fx).astype(F32)[..., None], (cy - fy).astype(F32)[..., None]
    x0, y0 = fx.astype(np.int64) % w, fy.astype(np.int64) % h
    x1, y1 = (x0 + 1) % w, (y0 + 1) % h
    a, b, c, d = t4[y0, x0], t4[y0, x1], t4[y1, x0], t4[y1, x1]
    top = a + (b - a) * tx
    bot = c + (d - c) * tx
    return (top + (bot - top) * ty).astype(F32)


def triplanar_sample(ctx, inputs, params):
    """One channel of a tiling material projected along x, y, z, blended by |n|^sharpness
    (wgsl/atlas/triplanar.wgsl)."""
    from patina.tex.reference import poly

    t = poly.type_of(ctx, "tile", inputs["tile"])
    tile = poly.fetch(inputs["tile"], t)
    pos = np.asarray(inputs["position"], F32)[..., :3]
    nrm = np.asarray(inputs["normal"], F32)[..., :3]
    a = np.abs(nrm)
    m = np.maximum(np.maximum(a[..., 0], a[..., 1]), np.maximum(a[..., 2], F32(1e-20)))[..., None]
    w = np.power(np.maximum((a / m).astype(F32), F32(1e-8)), F32(params["sharpness"])).astype(F32)
    w = np.where(m <= F32(1e-20), F32(1), w).astype(F32)
    w = (w / (w[..., 0:1] + w[..., 1:2] + w[..., 2:3])).astype(F32)
    th, tw = tile.shape[:2]
    kx, ky = F32(tw) / F32(params["scale"]), F32(th) / F32(params["scale"])
    half = F32(0.5)
    sx = _tp_sample(tile, pos[..., 1] * kx - half, -pos[..., 2] * ky - half)
    sy = _tp_sample(tile, pos[..., 0] * kx - half, -pos[..., 2] * ky - half)
    sz = _tp_sample(tile, pos[..., 0] * kx - half, -pos[..., 1] * ky - half)
    v = w[..., 0:1] * sx + w[..., 1:2] * sy + w[..., 2:3] * sz
    return {"out": poly.store(v.astype(F32), t)}
