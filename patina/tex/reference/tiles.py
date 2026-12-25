"""numpy reference for the shared tiles kernel (patina/tex/wgsl/pattern/tiles.wgsl),
used by the tiles and hex nodes.

Layout of every variant (internals 3.2 coordinates, texel centres):

- Rows are shifted half a row, and columns so that tile borders sit at least a
  quarter cell from x = 0: the tile border never falls on the image border,
  so ids, uv and bevels run straight across it (and the seam check sees an
  ordinary interior column).
- rect: row j, x' = u * cx - o_j with o_j = 0.5 - r/2 + r * (j odd); row_offset
  r in [-0.5, 0.5] (0.5 = half-bond bricks). With an odd row count the two rows
  that meet at the top and bottom border have the same offset.
- hex: pointy-top hexagons, cx per row, rows rounded up to an even count
  (that is what makes the offset rows wrap); stretched to fill the tile, with
  exact edge distances for the stretched shape. The hexagon a texel belongs
  to is chosen in integer arithmetic on the texel centre (exact rationals of
  the square power-of-two tile size), so texels on an edge or vertex go to
  the same hexagon on every device (lower row first, then the right-hand
  column, as floor rounds).

- rect extras (0 = off, hex passes 0): row_jitter adds
  row_jitter * (h_j - 0.5) cells to row j's shift (h_j hashed from the
  wrapped row, so it tiles); size_var moves each tile side in by its own
  random share of size_var x half a cell (smaller, off-centre tiles; the
  bevel cap follows the smaller face); corner rounds the face corners with
  that radius (texels, capped at what fits), as distance to a circle centred
  gap/2 + corner in from both cell borders.

- wear (0 = off): worn edges and faces, reference/wear.py.

Distances are in texels (gap and bevel arrive in texels). The bevel profile
is smoothstep(0, bevel, distance inside the gap), so height is smooth at the
gap edge and at the top; bevel is at least one texel (anti-aliasing) and at
most what fits in the tile.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference import rng
from patina.tex.reference.wear import piece

F32 = np.float32
LAYOUTS = ("rect", "hex")
PITCH = F32(0.8660254)          # hex row pitch in cell widths (sqrt(3) / 2)


def wrap(i, n):
    return np.mod(i, n).astype(np.int64)


def _uv(n):
    return ((np.arange(n, dtype=F32) + F32(0.5)) / F32(n)).astype(F32)


def tiles_kernel(ctx, layout, count, row_offset, gap, bevel, height_var, seed, origin=0.5,
                 row_jitter=0.0, size_var=0.0, corner=0.0, wear=0.0):
    """Returns {height, id, edge, uv} as the shader writes them."""
    w, h = ctx.size
    W, H = F32(w), F32(h)
    cx, cy = int(count[0]), int(count[1])
    s = rng.hash_seed(ctx.seed, seed)
    u = np.broadcast_to(_uv(w)[None, :], (h, w))
    v = np.broadcast_to(_uv(h)[:, None], (h, w))
    one, half, zero = F32(1.0), F32(0.5), F32(0.0)

    if layout == "hex":
        # Cell choice in integers (see tile_hex in the WGSL): X = Xn / N, rowf = Rn / N, N = 2n.
        cye = cy + (cy & 1)
        n = w
        N = 2 * n
        xs = np.arange(w, dtype=np.int64)[None, :]
        ys = np.arange(h, dtype=np.int64)[:, None]
        Xn = np.broadcast_to((2 * xs + 1) * cx, (h, w))
        Rn = np.broadcast_to((2 * ys + 1) * cye, (h, w))
        j0 = Rn // N
        best = None
        for dj in (0, 1):
            jj = j0 + dj
            drn = Rn - jj * N
            xo4 = 4 * Xn - (1 + 2 * (jj & 1)) * N
            ii = np.floor_divide(xo4 + 2 * N, 4 * N)
            dxn = xo4 - ii * 4 * N
            a_ = np.abs(dxn)
            met = np.maximum(2 * a_, a_ + 6 * np.abs(drn))
            if best is None:
                best = [met, ii, jj, dxn, drn]
            else:
                take = met < best[0]          # strict: the lower row wins a tie
                for k, val in enumerate((met, ii, jj, dxn, drn)):
                    best[k] = np.where(take, val, best[k])
        _, ii, jj, dxn, drn = best
        i = wrap(ii, cx)
        j = wrap(jj, cye)
        sx = (F32(n) / F32(cx)).astype(F32)
        sy = (F32(n) / (F32(cye) * PITCH)).astype(F32)
        dxc = (dxn.astype(F32) / F32(4 * N)).astype(F32)
        dyc = ((drn.astype(F32) / F32(N)).astype(F32) * PITCH).astype(F32)
        a = np.abs(dxc).astype(F32)
        b = np.abs(dyc).astype(F32)
        f2 = (one / np.sqrt((half / sx) * (half / sx) + (PITCH / sy) * (PITCH / sy))).astype(F32)
        d1 = ((half - a) * sx).astype(F32)
        d2 = ((half - (half * a + PITCH * b)) * f2).astype(F32)
        d, e = np.minimum(d1, d2).astype(F32), np.maximum(d1, d2).astype(F32)
        hm = (half * np.minimum(sx, f2)).astype(F32)
        fx = (half + dxc).astype(F32)
        fy = (half + dyc * PITCH).astype(F32)
        idv = (1 + j * cx + i).astype(np.uint32)
    else:
        og = F32(origin)
        yr = (v * F32(cy) + og).astype(F32)
        jr = np.floor(yr)
        fy = (yr - jr).astype(F32)
        j = wrap(jr.astype(np.int64), cy)
        sw = (W / F32(cx)).astype(F32)
        sh = (H / F32(cy)).astype(F32)
        r = F32(row_offset)
        o = (og - half * r + r * (j & 1).astype(F32)).astype(F32)
        if row_jitter > 0:
            hj = rng.u01(rng.hash2(rng.hash_seed(s, 2), j.astype(np.uint32), 0))
            o = (o + F32(row_jitter) * (hj - half).astype(F32)).astype(F32)
        xr = (u * F32(cx) - o).astype(F32)
        ir = np.floor(xr)
        fx = (xr - ir).astype(F32)
        i = wrap(ir.astype(np.int64), cx)
        dx = (np.minimum(fx, one - fx) * sw).astype(F32)
        hm = (half * np.minimum(sw, sh)).astype(F32)
        dy = (np.minimum(fy, one - fy) * sh).astype(F32)
        if size_var > 0:
            sv = rng.hash_seed(s, 3)
            iu, ju = i.astype(np.uint32), j.astype(np.uint32)
            mx = (half * F32(size_var) * sw).astype(F32)
            my = (half * F32(size_var) * sh).astype(F32)
            al, ar, at, ab = ((m * rng.u01(rng.hash3(sv, iu, ju, k))).astype(F32)
                              for m, k in ((mx, 0), (mx, 1), (my, 2), (my, 3)))
            dx = np.minimum((fx * sw).astype(F32) - al, ((one - fx) * sw).astype(F32) - ar).astype(F32)
            dy = np.minimum((fy * sh).astype(F32) - at, ((one - fy) * sh).astype(F32) - ab).astype(F32)
            hm = (half * np.minimum((sw - al - ar).astype(F32), (sh - at - ab).astype(F32))).astype(F32)
        d, e = np.minimum(dx, dy).astype(F32), np.maximum(dx, dy).astype(F32)
        if corner > 0:
            g0 = (half * F32(gap)).astype(F32)
            rc = (np.minimum(F32(corner), np.maximum(hm - g0, zero)) + g0).astype(F32)
            qx, qy = (rc - dx).astype(F32), (rc - dy).astype(F32)
            rd = (rc - np.sqrt(qx * qx + qy * qy)).astype(F32)
            d = np.where((qx > 0) & (qy > 0), rd, d).astype(F32)
        idv = (1 + j * cx + i).astype(np.uint32)

    g = (half * F32(gap)).astype(F32)
    bevel, face = F32(bevel), zero
    if wear > 0:
        key = rng.hash2(rng.hash_seed(s, 9), i.astype(np.uint32), j.astype(np.uint32))
        d, bevel, face = piece(key, u, v, (fx - half, fy - half), d, e, F32(2.0) * hm, bevel, F32(F32(2.0) * F32(wear)), W)
    din = (d - g).astype(F32)
    be = np.maximum(np.minimum(np.maximum(bevel, one), hm - g), F32(1e-4)).astype(F32)
    t = np.clip(din / be, zero, one).astype(F32)
    prof = (t * t * (F32(3.0) - F32(2.0) * t)).astype(F32)
    top = (one - F32(height_var) * rng.u01(rng.hash2(s, i.astype(np.uint32), j.astype(np.uint32)))).astype(F32)
    uv = np.stack([fx, fy], axis=-1).astype(F32)
    parity = ((i + j) % 2).astype(F32)
    return {"height": (prof * top * (one - face)).astype(F32), "id": idv, "edge": (one - prof).astype(F32),
            "uv": uv, "parity": parity}


# Node references (params as the shader sees them: gap and bevel in texels)

def tiles(ctx, inputs, p):
    co = float(p.get("column_offset", 0.0))
    origin = {"center": 0.5, "edge": 0.0}[p.get("align", "center")]
    if co == 0.0:
        return tiles_kernel(ctx, "rect", p["count"], p["row_offset"], p["gap"], p["bevel"],
                            p["height_var"], p["seed"], origin,
                            p.get("row_jitter", 0.0), p.get("size_var", 0.0), p.get("corner", 0.0), p["wear"])
    # column stagger: the row layout of the transposed grid, transposed back (square tiles)
    nx, ny = int(p["count"][0]), int(p["count"][1])
    o = tiles_kernel(ctx, "rect", (ny, nx), co, p["gap"], p["bevel"], p["height_var"], p["seed"],
                     origin, p.get("row_jitter", 0.0), p.get("size_var", 0.0), p.get("corner", 0.0), p["wear"])
    idt = o["id"].T.astype(np.int64) - 1          # 1 + col * ny + row in the transposed grid
    return {"height": np.ascontiguousarray(o["height"].T), "edge": np.ascontiguousarray(o["edge"].T),
            "id": (1 + (idt % ny) * nx + idt // ny).astype(np.uint32),
            "uv": np.ascontiguousarray(o["uv"].transpose(1, 0, 2)[..., ::-1]),
            "parity": np.ascontiguousarray(o["parity"].T)}


def hex(ctx, inputs, p):  # noqa: A001 - node name
    return tiles_kernel(ctx, "hex", p["count"], 0.0, p["gap"], p["bevel"],
                        p["height_var"], p["seed"], wear=p["wear"])


def tiles_ranges(params):
    return {"height": (0.0, 1.0), "edge": (0.0, 1.0), "uv": (0.0, 1.0), "parity": (0.0, 1.0)}
