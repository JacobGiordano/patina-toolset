"""Seam check of an atlas material: do the textures agree across UV cuts?

At every UV seam (two triangles that share an edge in 3D but lie on different islands), points along
the shared edge are sampled from both sides with the runtime's bilinear read of the gutter-filled
textures. Per channel the two sides' values are compared, against the field's own change over one
texel on one side, along the edge or across it into the triangle, whichever is larger (the
``baseline``: what bilinear sampling of two different texel grids, each reaching half a texel over
the edge, can differ by anyway). A 2D pattern laid over the atlas (W310) or a misplaced map
gives seam differences many times the baseline; a 3D-driven material gives about the baseline.

The normal is checked through what both sides must agree on even across a crease: the slope of the
height along the shared edge, decoded from each side's tangent-space normal in that side's
``genTangSpace`` frame (the triangle's exact dP/du and dP/dv', the normal interpolated along the
edge), as the runtime builds it. A frame error (a mirrored island read with the wrong bitangent
sign, a sheared island read as orthogonal) breaks it.

    from patina.tex.seams import seam_report
    rep = seam_report(state.mesh, res.fields, size)
    rep["channels"]["albedo"]["ratio"]      # seam p90 difference / baseline p90 difference

A flat field (a plain colour) has no change within a texel, so its baseline is floored at the smallest
difference that shows (half an 8-bit step; a thousandth of the height range) and the channel is marked
``flat``: a step there is a colour change at the cut (on a crease: a per-face colour), read as a size.
"""

from __future__ import annotations

import numpy as np

T_SAMPLES = (0.2, 0.35, 0.5, 0.65, 0.8)   # where along each seam edge
UNIT_FLOOR = 0.5 / 255                     # 0..1 channels: half an 8-bit step does not show
HEIGHT_FLOOR = 1e-3                        # height: a thousandth of the field's own range
SLOPE_FLOOR = 1e-3                         # normal edge slope (height change per unit length)


def _floor(ch: str, f) -> float:
    """The smallest within-texel change that counts for the ratio's baseline (see seam_report)."""
    if ch == "height":
        lo, hi = np.percentile(np.asarray(f, np.float64), (1, 99))
        return max(1e-9, HEIGHT_FLOOR * float(hi - lo))
    return UNIT_FLOOR


def seam_edges(mesh) -> list[tuple[int, int, int, int, int, int]]:
    """UV seams: (triangle a, corner i, corner j, triangle b, corner k, corner l) where a's corners
    i->j and b's corners k->l are the same 3D edge (same end points, by position) and a, b lie on
    different islands."""
    q = np.round(mesh.position.astype(np.float64) * 1e5).astype(np.int64)
    tri = mesh.triangles.astype(np.int64)
    isl = mesh.tri_island
    edges: dict = {}
    for t in range(len(tri)):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            ku, kv = tuple(q[tri[t, i]]), tuple(q[tri[t, j]])
            key = (ku, kv) if ku < kv else (kv, ku)
            first = ku < kv
            edges.setdefault(key, []).append((t, i, j) if first else (t, j, i))
    out = []
    for ts in edges.values():
        if len(ts) != 2:
            continue
        (a, i, j), (b, k, l) = ts
        if isl[a] != isl[b] and isl[a] > 0 and isl[b] > 0:
            out.append((a, i, j, b, k, l))
    return out


def _face_angle(mesh, a: int, b: int) -> float:
    """Angle in degrees between the face normals of triangles a and b."""
    n = []
    for t in (a, b):
        p = mesh.position[mesh.triangles[t]].astype(np.float64)
        c = np.cross(p[1] - p[0], p[2] - p[0])
        n.append(c / max(np.linalg.norm(c), 1e-30))
    return float(np.degrees(np.arccos(np.clip(np.dot(n[0], n[1]), -1.0, 1.0))))


def _texel(mesh, size: int, t: int, c: int) -> np.ndarray:
    u, v = mesh.uv[mesh.triangles[t, c]].astype(np.float64)
    return np.array([u * size - 0.5, (1.0 - v) * size - 0.5])     # texel centres at integers


def bilinear(a: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Clamped bilinear read at continuous texel coordinates (centres at integers), like a sampler."""
    h, w = a.shape[:2]
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)
    x0 = np.minimum(np.floor(x).astype(np.int64), w - 2)
    y0 = np.minimum(np.floor(y).astype(np.int64), h - 2)
    fx, fy = x - x0, y - y0
    if a.ndim == 3:
        fx, fy = fx[:, None], fy[:, None]
    p = a.astype(np.float64)
    top = p[y0, x0] * (1 - fx) + p[y0, x0 + 1] * fx
    bot = p[y0 + 1, x0] * (1 - fx) + p[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bot * fy


def _frame(ft, fb, nws):
    """genTangSpace T, B (unit, B with the mirror sign) from sampled frame and normal maps."""
    n = nws / np.maximum(np.linalg.norm(nws, axis=-1, keepdims=True), 1e-30)
    t = ft - n * (ft * n).sum(-1, keepdims=True)
    t /= np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-30)
    nxt = np.cross(n, t)
    s = np.where((nxt * fb).sum(-1, keepdims=True) < 0, -1.0, 1.0)
    return t, s * nxt


def _side(mesh, size, t, i, j, ts):
    a, b = _texel(mesh, size, t, i), _texel(mesh, size, t, j)
    pts = a[None] + (b - a)[None] * ts[:, None]
    step = (b - a) / max(np.linalg.norm(b - a), 1e-12)          # one texel along the edge
    c = _texel(mesh, size, t, 3 - i - j)
    perp = np.array([-step[1], step[0]])
    if np.dot(perp, c - a) < 0:
        perp = -perp                                            # one texel into the triangle
    return pts, step, perp


def seam_report(mesh, fields: dict, size: int, *,
                channels=("albedo", "roughness", "metallic", "height"), samples=T_SAMPLES,
                max_angle: float | None = None) -> dict:
    """Seam differences per channel, and the edge slope of the normal when ``fields`` has a
    ``normal``. See the module docstring. ``max_angle`` (degrees) keeps only the seams whose two
    triangles' face normals differ by less: the cuts on smooth surfaces, without the real creases
    where a colour step (AO dirt, a triplanar face change) is expected."""
    from patina.tex.atlas import triangle_frames

    seams = seam_edges(mesh)
    if max_angle is not None:
        seams = [sm for sm in seams if _face_angle(mesh, sm[0], sm[3]) < max_angle]
    ts = np.asarray(samples, np.float64)
    ftri, btri = triangle_frames(mesh, size)
    nrm = mesh.normal.astype(np.float64)
    pa, pb, sa, xa, eworld = [], [], [], [], []
    fa, fb, na, nb = [], [], [], []
    for a, i, j, b, k, l in seams:
        A, stepA, perpA = _side(mesh, size, a, i, j, ts)
        B, _, _ = _side(mesh, size, b, k, l, ts)
        if np.linalg.norm(A[-1] - A[0]) < 1.0 or np.linalg.norm(B[-1] - B[0]) < 1.0:
            continue                                            # edges under a texel long
        pa.append(A)
        pb.append(B)
        sa.append(A + stepA[None])
        xa.append(A + perpA[None])
        p0 = mesh.position[mesh.triangles[a, i]].astype(np.float64)
        p1 = mesh.position[mesh.triangles[a, j]].astype(np.float64)
        e = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-12)
        eworld.append(np.repeat(e[None], len(ts), 0))
        for t_, c0, c1, F, Nl in ((a, i, j, fa, na), (b, k, l, fb, nb)):
            F.append(np.repeat(np.stack([ftri[t_], btri[t_]])[None], len(ts), 0))
            n0, n1 = nrm[mesh.triangles[t_, c0]], nrm[mesh.triangles[t_, c1]]
            Nl.append(n0[None] * (1 - ts[:, None]) + n1[None] * ts[:, None])
    rep = {"seams": len(seams), "checked": len(pa), "samples": len(pa) * len(ts), "channels": {}}
    if not pa:
        return rep
    pa, pb, sa, xa, eworld, fa, fb, na, nb = (np.concatenate(x)
                                              for x in (pa, pb, sa, xa, eworld, fa, fb, na, nb))

    def stats(fa, fb, fs, fx, floor):
        d = np.abs(fa - fb)
        base = np.maximum(np.abs(fa - fs), np.abs(fa - fx))
        if d.ndim == 2:
            d, base = d.max(-1), base.max(-1)
        p90, b90 = float(np.percentile(d, 90)), float(np.percentile(base, 90))
        # a flat field has no change within a texel: dividing by ~0 gave ratios like 251433 for a
        # colour step on a crease; the floor is the smallest difference that shows
        return {"median": float(np.median(d)), "p90": p90, "max": float(d.max()),
                "baseline_p90": b90, "ratio": p90 / max(b90, floor, 1e-6), "flat": b90 < floor}

    for ch in channels:
        if ch not in fields:
            continue
        f = fields[ch]
        f = f[..., :3] if f.ndim == 3 else f
        rep["channels"][ch] = stats(bilinear(f, pa[:, 0], pa[:, 1]), bilinear(f, pb[:, 0], pb[:, 1]),
                                    bilinear(f, sa[:, 0], sa[:, 1]), bilinear(f, xa[:, 0], xa[:, 1]),
                                    _floor(ch, f))
    if "normal" in fields:
        def slope(p, frame, nw):
            n_ts = bilinear(fields["normal"][..., :3], p[:, 0], p[:, 1])
            T, B = _frame(frame[:, 0], frame[:, 1], nw)
            z = np.maximum(n_ts[:, 2], 1e-6)
            gT, gB = -n_ts[:, 0] / z, -n_ts[:, 1] / z           # height slope along T and B
            return gT * (eworld * T).sum(-1) + gB * (eworld * B).sum(-1)
        rep["channels"]["normal_edge_slope"] = stats(slope(pa, fa, na), slope(pb, fb, nb), slope(sa, fa, na),
                                                     slope(xa, fa, na), SLOPE_FLOOR)
    return rep


__all__ = ["seam_edges", "seam_report", "bilinear"]
