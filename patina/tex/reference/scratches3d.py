"""Host setup and numpy reference of scratches3d (patina/tex/wgsl/pattern/scratches3d.wgsl): same
operation order, float32.

How it works (all lengths in metres, the position map's unit):

- Space is cut into cubes of edge ``cell`` = CELL_FACTOR x R0 rounded up to a power of 2^(1/4),
  with R0 = 0.65 x longest length + bundle_width / 2 + width / 2 (how far a stroke's hairlines
  reach from its centre). Each cube holds floor(lam) or floor(lam) + 1 strokes
  (lam = density x cell^2), centres uniform in the cube.
- A texel looks at the 27 cubes around its position. A stroke counts with weight
  w = 1 - smoothstep(0.4, 0.6, |(centre - p) . n| / cell): centres in a slab one cell thick around
  the surface, so a flat surface sees density strokes per square metre. The texel's offset from the
  centre is measured in its tangent plane (the normal component dropped), so the pattern depends on
  the position and the normal only, never on the UV layout.
- Stroke direction: ``direction`` projected onto the tangent plane, blended into a random per-stroke
  direction where the surface faces along it (projection shorter than 0.5, fully random below
  0.2), then turned in the tangent plane by a random angle within +-spread / 2.
- bundle_size > 1: each hairline is shifted across by up to +-bundle_width / 2 and along by up to
  +-0.15 x the stroke length, has 0.7-1.0 x its length and turns by up to +-fan.
- Hairline cross-section (a V groove), taper and breakup as in scratches version 2, but a flatter
  envelope (1 - t^4: full strength over most of the length, fading near the ends; with taper
  1 - u^4 from the start) that fades the strength only, never the width; the breakup cuts the hairline into 8 stretches. Hairlines thinner (or shorter)
  than a texel are widened to one texel half-width and dimmed by the same factor (the average
  stays), the widening capped so the 27-cube search still covers the hairline.
- out = max over hairlines of depth x envelope x cross-section x w; id = u01 of the stroke hash of
  the strongest hairline (0 where out is 0).
"""

from __future__ import annotations

import math

import numpy as np

from patina.tex.reference.rng import hash2, hash3, hash_seed, lowbias32, u01

F32 = np.float32
U32 = np.uint32
MAX_PER_CELL = 32        # strokes per cube (27 cubes are searched per texel)
CELL_FACTOR = 1.55       # cell edge / R0: sqrt((1.2 R0)^2 + (0.6 cell)^2) < cell
WIDEN_CAP = 0.1          # widening of hw and hl capped at this x R0 each
BREAKUP_STRETCHES = 8.0  # breakup stretches per hairline


def _u(c):
    return (np.asarray(c, np.int64) & 0xFFFFFFFF).astype(U32)


def cell_size(r0: float) -> float:
    """Cube edge: at least CELL_FACTOR x r0, rounded up to a power of 2^(1/4), so small changes of
    width or length keep the same strokes in the same places."""
    return 2.0 ** (math.ceil(4.0 * math.log2(CELL_FACTOR * r0) - 1e-9) / 4.0)


def setup(ctx, p) -> dict:
    """Kernel params (also what the reference uses). p: kernel values of the node's params."""
    lo, hi = (float(x) for x in p["length"])
    lo, hi = min(lo, hi), max(lo, hi)
    width = float(p["width"])
    bw = float(p["bundle_width"]) if int(p["bundle_size"]) > 1 else 0.0
    r0 = 0.65 * hi + 0.5 * bw + 0.5 * width
    cell = cell_size(r0)
    lam = float(p["density"]) * cell * cell
    d = [float(x) for x in p["direction"][:3]]
    dl = math.sqrt(sum(x * x for x in d))
    has_dir = dl > 1e-6
    dn = tuple(x / dl for x in d) + (0.0,) if has_dir else (0.0, 0.0, 0.0, 0.0)
    if not ctx.wrap and ctx.texel_density > 0:
        tpu = float(ctx.texel_density)
    else:
        tpu = float(ctx.size[0])
    dlo, dhi = (float(x) for x in p["depth"])
    return {
        "dir": dn, "cell": cell, "inv_cell": 1.0 / cell, "lam": lam, "len_lo": lo, "len_hi": hi,
        "width": width, "bundle_width": bw, "bundle": int(p["bundle_size"]),
        "spread": float(p["spread"]) * math.pi / 180.0, "fan": float(p["fan"]) * math.pi / 180.0,
        "depth_lo": dlo, "depth_hi": dhi, "breakup": float(p["breakup"]), "taper": float(p["taper"]),
        "texel": 1.0 / tpu, "cap": WIDEN_CAP * r0, "reach": 1.25 * r0,
        "has_dir": int(has_dir), "seed_hash": int(hash_seed(ctx.seed, p["seed"])),
    }


def check_density(p) -> str | None:
    """E205 text when density x cell area needs more than MAX_PER_CELL strokes per cube."""
    lo, hi = (float(x) for x in p["length"])
    hi = max(lo, hi)
    bw = float(p["bundle_width"]) if int(p["bundle_size"]) > 1 else 0.0
    r0 = 0.65 * hi + 0.5 * bw + 0.5 * float(p["width"])
    cell = cell_size(r0)
    lam = float(p["density"]) * cell * cell
    if math.ceil(F32(lam)) > MAX_PER_CELL:
        top = MAX_PER_CELL / (cell * cell)
        return (f"density x cell area = {p['density']:g} per m2 x ({cell:.3g} m)^2 = {lam:.3g} "
                f"strokes per cell; at most {MAX_PER_CELL} are allowed (the cell is about "
                f"{CELL_FACTOR} x (0.65 x longest length + bundle_width / 2 + width / 2)). "
                f"Lower density to {top:.0f} or below, or shorten length")
    return None


def _smoothstep(a, b, x):
    t = np.clip((x - F32(a)) / (F32(b) - F32(a)), F32(0), F32(1)).astype(F32)
    return (t * t * (F32(3) - F32(2) * t)).astype(F32)


def _dot(a, b):
    return (a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]).astype(F32)


def _cross(a, b):
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                     a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1).astype(F32)


def _r(h, k):
    return u01(lowbias32(h ^ U32(k))).astype(F32)


def hairline(px, py, hl, hw, depth, hb, taper, breakup):
    """Mirrors hairline() in scratches3d.wgsl (arrays; metres)."""
    one, zero = F32(1), F32(0)
    t = (px / hl).astype(F32)
    inside = (t >= F32(-1)) & (t <= one)
    tt = (t * t).astype(F32)
    es = (one - tt * tt).astype(F32)
    u = ((t + one) * F32(0.5)).astype(F32)
    uu = (u * u).astype(F32)
    env = (es + ((one - uu * uu) - es) * F32(taper)).astype(F32)
    env = np.where(inside, env, zero).astype(F32)
    e = np.clip(one - np.abs(py) / hw, zero, one).astype(F32)
    if breakup > 0.0:
        sx = ((px + hl) / (hl * F32(2.0 / BREAKUP_STRETCHES))).astype(F32)
        f = np.floor(sx)
        fr = (sx - f).astype(F32)
        k0 = np.maximum(np.where(np.isfinite(f), f, 0), 0).astype(np.int64).astype(U32)
        a = u01(hash2(hb, k0, U32(9))).astype(F32)
        b = u01(hash2(hb, k0 + U32(1), U32(9))).astype(F32)
        nz = (a + (b - a) * fr).astype(F32)
        e = (e * (one - F32(breakup) * _smoothstep(0.4, 0.7, nz))).astype(F32)
    return np.where(inside, (depth * env * e), zero).astype(F32)


def scratches3d(ctx, inputs, p):
    k = setup(ctx, p)
    pos = np.asarray(inputs["position"], F32)[..., :3]
    nrm = np.asarray(inputs["normal"], F32)[..., :3]
    shape = pos.shape[:2]
    nl = np.sqrt(_dot(nrm, nrm)).astype(F32)
    ok = nl > F32(1e-6)
    nrm = np.where(ok[..., None], nrm / np.where(ok, nl, F32(1))[..., None],
                   np.array([0, 0, 1], F32)).astype(F32)
    one, zero = F32(1), F32(0)
    s = U32(k["seed_hash"])
    s2 = hash2(s, U32(0x5C3A7E11), U32(1))
    cell, inv = F32(k["cell"]), F32(k["inv_cell"])
    lam = F32(k["lam"])
    nfl = np.floor(lam)
    base_n = int(nfl)
    frac = F32(lam - nfl)
    texel = F32(k["texel"])
    cap = F32(k["cap"])
    reach2 = F32(k["reach"]) * F32(k["reach"])
    dvec = np.array(k["dir"][:3], F32)
    bundle = int(k["bundle"])
    # per-texel tangent direction of `direction`
    dd = _dot(nrm, np.broadcast_to(dvec, nrm.shape))
    dt = (dvec - nrm * dd[..., None]).astype(F32)
    dtl = np.sqrt(_dot(dt, dt)).astype(F32)
    if k["has_dir"]:
        g = (one - _smoothstep(0.2, 0.5, dtl)).astype(F32)
    else:
        g = np.ones(shape, F32)
    dtn = (dt / np.maximum(dtl, F32(1e-12))[..., None]).astype(F32)
    alt = np.where((np.abs(nrm[..., 0]) < F32(0.9))[..., None], np.array([1, 0, 0], F32),
                   np.array([0, 1, 0], F32)).astype(F32)
    perp = _cross(nrm, alt)
    perp = (perp / np.sqrt(_dot(perp, perp))[..., None]).astype(F32)

    q = (pos * inv).astype(F32)
    ci = np.floor(q).astype(np.int64)
    best = np.zeros(shape, F32)
    bid = np.zeros(shape, F32)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                c = ci + np.array([dx, dy, dz])
                h = hash3(s, _u(c[..., 0]), _u(c[..., 1]), _u(c[..., 2]))
                cnt = base_n + (u01(lowbias32(h ^ U32(0x2F6B4C1D))) < frac).astype(np.int64)
                for j in range(base_n + 1):
                    live = j < cnt
                    if not live.any():
                        continue
                    hk = hash2(s2, h, U32(j))
                    cen = ((c.astype(F32) + np.stack([_r(hk, 0x68E31DA4), _r(hk, 0xB5297A4D),
                                                       _r(hk, 0x1B56C4E9)], -1)) * cell).astype(F32)
                    e = (cen - pos).astype(F32)
                    dn = _dot(e, nrm)
                    w = (one - _smoothstep(0.4, 0.6, (np.abs(dn) * inv).astype(F32))).astype(F32)
                    et = (e - nrm * dn[..., None]).astype(F32)
                    live = live & (w > zero) & (_dot(et, et) <= reach2)
                    if not live.any():
                        continue
                    # stroke direction
                    rv = (np.stack([_r(hk, 0x3C6EF372), _r(hk, 0xA54FF53A), _r(hk, 0x510E527F)], -1)
                          * F32(2) - one).astype(F32)
                    rt = (rv - nrm * _dot(nrm, rv)[..., None]).astype(F32)
                    rtl = np.sqrt(_dot(rt, rt)).astype(F32)
                    rtn = (rt / np.maximum(rtl, F32(1e-12))[..., None]).astype(F32)
                    b0 = (dtn * (one - g)[..., None] + rtn * g[..., None]).astype(F32)
                    bl = np.sqrt(_dot(b0, b0)).astype(F32)
                    good = bl > F32(1e-6)
                    tv = np.where(good[..., None], b0 / np.where(good, bl, one)[..., None],
                                  perp).astype(F32)
                    th = ((_r(hk, 0x9B05688C) - F32(0.5)) * F32(k["spread"])).astype(F32)
                    ct, st = np.cos(th).astype(F32), np.sin(th).astype(F32)
                    tv = (tv * ct[..., None] + _cross(nrm, tv) * st[..., None]).astype(F32)
                    bv = _cross(nrm, tv)
                    x = (-_dot(et, tv)).astype(F32)
                    y = (-_dot(et, bv)).astype(F32)
                    ln = (F32(k["len_lo"]) + (F32(k["len_hi"]) - F32(k["len_lo"]))
                          * _r(hk, 0x1F83D9AB)).astype(F32)
                    sid = u01(hk).astype(F32)
                    for b in range(bundle):
                        hb = hash2(hk, U32(b), U32(3))
                        if bundle > 1:
                            across = ((_r(hb, 0x5BE0CD19) - F32(0.5)) * F32(k["bundle_width"])).astype(F32)
                            along = ((_r(hb, 0x6A09E667) - F32(0.5)) * F32(0.3) * ln).astype(F32)
                            lf = (F32(0.7) + F32(0.3) * _r(hb, 0xBB67AE85)).astype(F32)
                            fa = ((F32(2) * _r(hb, 0xC1059ED8) - one) * F32(k["fan"])).astype(F32)
                        else:
                            across = along = np.zeros(shape, F32)
                            lf = np.ones(shape, F32)
                            fa = np.zeros(shape, F32)
                        xr = (x - along).astype(F32)
                        yr = (y - across).astype(F32)
                        cf, sf = np.cos(fa).astype(F32), np.sin(fa).astype(F32)
                        px = (cf * xr + sf * yr).astype(F32)
                        py = (-sf * xr + cf * yr).astype(F32)
                        hl = (F32(0.5) * ln * lf).astype(F32)
                        hw = (F32(0.5) * F32(k["width"]) * (F32(0.6) + F32(0.4) * _r(hb, 0x367CD507))).astype(F32)
                        dep = (F32(k["depth_lo"]) + (F32(k["depth_hi"]) - F32(k["depth_lo"]))
                               * _r(hb, 0x3070DD17)).astype(F32)
                        hle = np.minimum(np.maximum(hl, texel), hl + cap).astype(F32)
                        hwe = np.minimum(np.maximum(hw, texel), hw + cap).astype(F32)
                        dep = (dep * (hw / hwe) * (hl / hle) * w).astype(F32)
                        v = hairline(px, py, hle, hwe, dep, hash2(hb, U32(7), U32(0)) >> U32(8),
                                     k["taper"], k["breakup"])
                        v = np.where(live, v, zero).astype(F32)
                        up = v > best
                        best = np.where(up, v, best).astype(F32)
                        bid = np.where(up, sid, bid).astype(F32)
    return {"out": best, "id": bid}
