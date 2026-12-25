"""numpy reference for the points node: scatter's stamps (patina/tex/reference/scatter.py) at
positions the recipe lists instead of random ones.

Stamp k sits at positions[k] (tile fractions) plus an optional random jitter; its size factor,
angle and value come from the same hash streams scatter uses (keys 2, 3, 4 of the node's seed;
jitter keys 0 and 1), so ``scale``, ``angle_spread`` and ``value`` ranges behave as in scatter.
The stamps are drawn by scatter's kernel (pattern/scatter.wgsl) through scatter's bucket table.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.scatter import MIN_HALF, WIDTH_SHAPES, _lerp, natural_strength, render_stamps

F32 = np.float32


MAX_MARKS = 8192


def repeated_positions(p) -> np.ndarray:
    """positions (n, 2) in tile fractions. With repeat=(nx, ny) each listed position is a spot inside
    one cell of an nx x ny grid whose cells start at the image's top-left corner, and the list is drawn
    in every cell: mark (cell j, i; position k) sits at ((i + x_k) / nx, (j + y_k) / ny); order: row by
    row, then column, then the list (id = 1 + that index)."""
    pos = np.asarray(p["positions"], dtype=np.float64).reshape(-1, 2)
    nx, ny = (int(x) for x in p.get("repeat", (1, 1)))
    if nx == 1 and ny == 1:
        return pos
    if len(pos) * nx * ny > MAX_MARKS:
        from patina.core.registry import RegistryError
        raise RegistryError(f"points: {len(pos)} positions x repeat {nx} x {ny} = {len(pos) * nx * ny} marks; "
                            f"at most {MAX_MARKS}")
    j, i = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    cx = (i.reshape(-1, 1) + pos[None, :, 0]) / nx
    cy = (j.reshape(-1, 1) + pos[None, :, 1]) / ny
    return np.stack([cx.reshape(-1), cy.reshape(-1)], axis=-1)


def point_stamps(ctx, p):
    """Stamp arrays (float32) like scatter.make_stamps: x, y (texels), cos, sin, hl, hw, v."""
    w, h = ctx.size
    pos = repeated_positions(p)
    n = len(pos)
    s = rng.hash_seed(ctx.seed, p["seed"])
    i = np.arange(n, dtype=np.uint32)

    def hk(k):
        return rng.u01(rng.hash2(s, i, np.uint32(k))).astype(F32)

    jit = F32(p["jitter"])            # texels (a Length)
    x = (pos[:, 0].astype(F32) * F32(w) + (hk(0) * F32(2.0) - F32(1.0)) * jit).astype(F32)
    y = (pos[:, 1].astype(F32) * F32(h) + (hk(1) * F32(2.0) - F32(1.0)) * jit).astype(F32)
    x = (x - F32(w) * np.floor(x / F32(w))).astype(F32)
    y = (y - F32(h) * np.floor(y / F32(h))).astype(F32)
    hs, ha, hv = hk(2), hk(3), hk(4)
    ang = ((F32(p["angle"]) + (ha - F32(0.5)) * F32(p["angle_spread"])) * F32(0.017453292)).astype(F32)
    slo, shi = p["scale"]
    hl = (F32(p["size"]) * _lerp(slo, shi, hs)).astype(F32)
    shape = p["shape"]
    hw = (hl * F32(p["aspect"])).astype(F32) if shape in WIDTH_SHAPES else hl
    vlo, vhi = p["value"]
    val = _lerp(vlo, vhi, hv).astype(F32)
    # thin-feature widening with matching dimming, as scatter.make_stamps
    hl_e = np.maximum(hl, F32(MIN_HALF)).astype(F32)
    hw_e = np.maximum(hw, F32(MIN_HALF)).astype(F32)
    if shape == "line":
        dim = (hw / hw_e) * (np.minimum(hl, hl_e) / hl_e)
    elif shape in ("leaf", "tuft"):
        dim = (hl / hl_e) * (hl / hl_e)
        hw_e = (hl_e * (hw / np.maximum(hl, F32(1e-30)))).astype(F32)
    else:
        dim = (hl / hl_e) * (hl / hl_e)
        hw_e = hl_e
    val = (val * dim).astype(F32)
    return {"x": x, "y": y, "c": np.cos(ang).astype(F32), "s": np.sin(ang).astype(F32),
            "hl": hl_e, "hw": hw_e, "v": val}


def points(ctx, inputs, p):
    st = point_stamps(ctx, p)
    out, ids, uv = render_stamps(ctx, p["shape"], p["profile"], p["softness"], p["combine"], st,
                                 seed_hash=int(rng.hash_seed(ctx.seed, p["seed"])),
                                 natural=natural_strength(p))
    return {"height": out, "id": ids, "uv": uv}


def points_ranges(params):
    from patina.tex.reference.scatter import UV_REACH

    hi = max(params["value"])
    uv = (-UV_REACH, UV_REACH)
    if params["combine"] == "add":
        nx, ny = params.get("repeat", (1, 1))
        return {"height": (0.0, hi * len(params["positions"]) * int(nx) * int(ny)), "uv": uv}
    return {"height": (0.0, hi), "uv": uv}
