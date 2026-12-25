"""Frozen-mesh sample shapes built in numpy (tests, docs, goldens).

They follow internals 6 the way the Blender worker does: split vertices (one per distinct corner
normal), counter-clockwise triangles seen from outside, per-triangle part and material ids, and the
sharp-edge list for every manifold edge whose face normals differ by at least ``edge_angle``.

- ``beveled_box_pair()``: a chamfered body box and a smaller chamfered lid box on top of it; two
  parts (``body``, ``lid``) and two materials (``paint``, ``steel``: the body's bottom face is steel
  too, so a material boundary runs inside a part). Every chamfer is 45 degrees, so every edge is
  sharp.
- ``cylinder()``: a smooth-sided cylinder with flat caps (sharp rims, one part, one material). Its
  side is one smooth surface, so the atlas pack has to cut it itself.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np

from patina.mesh.frozen import FrozenMesh, from_arrays


class _Builder:
    def __init__(self):
        self.pos: list = []
        self.nrm: list = []
        self.tri: list = []
        self.part: list = []
        self.mat: list = []
        self._key: dict = {}

    def vertex(self, p, n) -> int:
        key = (tuple(np.round(np.asarray(p, np.float64), 7)), tuple(np.round(np.asarray(n, np.float64), 5)))
        i = self._key.get(key)
        if i is None:
            i = len(self.pos)
            self._key[key] = i
            self.pos.append(p)
            self.nrm.append(n)
        return i

    def triangle(self, a, b, c, part, mat):
        self.tri.append((a, b, c))
        self.part.append(part)
        self.mat.append(mat)


def _sharp_edges(pos, nrm, tri, part, edge_angle_deg):
    """Manifold edges (by position) whose two face normals differ by >= edge_angle."""
    pos = np.asarray(pos, np.float64)
    tri = np.asarray(tri)
    p = pos[tri]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    centre = p.mean(axis=1)
    q = np.round(pos * 1e6).astype(np.int64)
    edges: dict = {}
    for t, (a, b, c) in enumerate(tri):
        for u, v in ((a, b), (b, c), (c, a)):
            ku, kv = tuple(q[u]), tuple(q[v])
            key = (min(ku, kv), max(ku, kv))
            edges.setdefault(key, []).append((t, u, v))
    cos_lim = math.cos(math.radians(edge_angle_deg))
    seg, convex, spart, snorm = [], [], [], []
    for key in sorted(edges):
        faces = edges[key]
        if len(faces) != 2:
            continue
        (t1, u, v), (t2, _, _) = faces
        if part[t1] != part[t2] or float(fn[t1] @ fn[t2]) > cos_lim:
            continue
        seg.append(np.concatenate([pos[u], pos[v]]))
        # convex when the second face's centre lies behind the first face's plane
        convex.append(1 if float((centre[t2] - centre[t1]) @ fn[t1]) < 0 else 0)
        spart.append(part[t1])
        snorm.append(np.concatenate([fn[t1], fn[t2]]))
    E = len(seg)
    return {
        "sharp_segments": np.array(seg, np.float32).reshape(E, 6),
        "sharp_convex": np.array(convex, np.uint32),
        "sharp_part": np.array(spart, np.uint32),
        "sharp_normals": np.array(snorm, np.float32).reshape(E, 6),
        "sharp_group": np.arange(E, dtype=np.uint32),
    }


def _finish(b: _Builder, parts, materials, edge_angle_deg=20.0) -> FrozenMesh:
    arrays = {
        "position": np.array(b.pos, np.float32),
        "normal": np.array(b.nrm, np.float32),
        "triangles": np.array(b.tri, np.uint32),
        "tri_part": np.array(b.part, np.uint32),
        "tri_material": np.array(b.mat, np.uint32),
    }
    arrays.update(_sharp_edges(arrays["position"], arrays["normal"], arrays["triangles"],
                               arrays["tri_part"], edge_angle_deg))
    header = {"frozen_mesh": 1, "units": "m", "up": "+Z", "handedness": "right", "winding": "ccw",
              "edge_angle_deg": edge_angle_deg, "parts": list(parts), "materials": list(materials),
              "counts": {"V": len(b.pos), "T": len(b.tri), "E": int(arrays["sharp_segments"].shape[0])},
              "blender": "numpy fixture"}
    return from_arrays(arrays, header)


def _convex_face(b: _Builder, pts, centre, part, mat):
    """Add a planar convex face (any vertex order) as a CCW fan, flat-shaded."""
    pts = np.asarray(pts, np.float64)
    c = pts.mean(axis=0)
    n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
    if np.linalg.norm(n) < 1e-12:
        n = np.cross(pts[2] - pts[0], pts[3] - pts[0])
    n /= np.linalg.norm(n)
    if n @ (c - centre) < 0:
        n = -n
    # order around the face normal
    e1 = pts[0] - c
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    ang = np.arctan2((pts - c) @ e2, (pts - c) @ e1)
    order = np.argsort(ang, kind="stable")
    ids = [b.vertex(pts[i].astype(np.float32), n.astype(np.float32)) for i in order]
    for k in range(1, len(ids) - 1):
        b.triangle(ids[0], ids[k], ids[k + 1], part, mat)


def _chamfered_box(b: _Builder, centre, half, bevel, part, mat, bottom_mat=None):
    centre = np.asarray(centre, np.float64)
    h = np.asarray(half, np.float64)
    i = h - bevel
    # 6 main faces
    for ax in range(3):
        for s in (1, -1):
            o1, o2 = [a for a in range(3) if a != ax]
            pts = []
            for s1, s2 in itertools.product((1, -1), repeat=2):
                p = np.zeros(3)
                p[ax] = s * h[ax]
                p[o1] = s1 * i[o1]
                p[o2] = s2 * i[o2]
                pts.append(centre + p)
            m = bottom_mat if (ax == 2 and s == -1 and bottom_mat is not None) else mat
            _convex_face(b, pts, centre, part, m)
    # 12 edge chamfers
    for a1, a2 in ((0, 1), (0, 2), (1, 2)):
        a3 = 3 - a1 - a2
        for s1, s2 in itertools.product((1, -1), repeat=2):
            pts = []
            for s3 in (1, -1):
                for which in (a1, a2):
                    p = np.zeros(3)
                    p[a1] = s1 * (h[a1] if which == a1 else i[a1])
                    p[a2] = s2 * (h[a2] if which == a2 else i[a2])
                    p[a3] = s3 * i[a3]
                    pts.append(centre + p)
            _convex_face(b, pts, centre, part, mat)
    # 8 corner triangles
    for sx, sy, sz in itertools.product((1, -1), repeat=3):
        s = np.array([sx, sy, sz], np.float64)
        pts = []
        for ax in range(3):
            p = s * i
            p[ax] = s[ax] * h[ax]
            pts.append(centre + p)
        _convex_face(b, pts, centre, part, mat)


def beveled_box_pair(bevel: float = 0.01) -> FrozenMesh:
    """Body 0.6 x 0.3 x 0.2 m (part 0) and a lid 0.2 x 0.1 x 0.05 m on top (part 1).

    Materials: 0 ``paint`` (body), 1 ``steel`` (lid and the body's bottom face).
    """
    b = _Builder()
    _chamfered_box(b, (0, 0, 0.1), (0.3, 0.15, 0.1), bevel, part=0, mat=0, bottom_mat=1)
    _chamfered_box(b, (0.05, 0, 0.225), (0.1, 0.05, 0.025), bevel * 0.5, part=1, mat=1)
    return _finish(b, ["body", "lid"], ["paint", "steel"])


def cylinder(radius: float = 0.15, height: float = 0.4, segments: int = 24) -> FrozenMesh:
    """Smooth side (radial normals), flat caps. One part ``barrel``, one material ``steel``."""
    b = _Builder()
    ang = [2 * math.pi * k / segments for k in range(segments)]
    ring = [(radius * math.cos(a), radius * math.sin(a)) for a in ang]
    for k in range(segments):
        k2 = (k + 1) % segments
        (x0, y0), (x1, y1) = ring[k], ring[k2]
        n0 = (math.cos(ang[k]), math.sin(ang[k]), 0.0)
        n1 = (math.cos(ang[k2]), math.sin(ang[k2]), 0.0)
        a = b.vertex((x0, y0, 0.0), n0)
        c = b.vertex((x1, y1, 0.0), n1)
        d = b.vertex((x1, y1, height), n1)
        e = b.vertex((x0, y0, height), n0)
        b.triangle(a, c, d, 0, 0)
        b.triangle(a, d, e, 0, 0)
    for z, nz in ((height, 1.0), (0.0, -1.0)):
        ctr = b.vertex((0.0, 0.0, z), (0.0, 0.0, nz))
        for k in range(segments):
            k2 = (k + 1) % segments
            p = b.vertex((ring[k][0], ring[k][1], z), (0.0, 0.0, nz))
            q = b.vertex((ring[k2][0], ring[k2][1], z), (0.0, 0.0, nz))
            if nz > 0:
                b.triangle(ctr, p, q, 0, 0)
            else:
                b.triangle(ctr, q, p, 0, 0)
    return _finish(b, ["barrel"], ["steel"])


SAMPLES = {"beveled_box_pair": beveled_box_pair, "cylinder": cylinder}


def thin_lid(a: float = 0.15, b: float = 0.10, h: float = 0.06, t: float = 0.003) -> FrozenMesh:
    """An upside-down tray (a lid): outer box ``[-a, a] x [-b, b] x [0, h]`` with a cavity open at the bottom,
    walls and top ``t`` thick. One part ``lid``, one material ``paint``. Closed and manifold; every edge is
    90 degrees. The edge-distance thin-lid test: inner lip edges must not reach the outer faces, and outer
    edges must not reach the inner faces, although both lie only ``t`` (or ``t * sqrt 2``) away in 3D."""
    bld = _Builder()
    ai, bi, hi = a - t, b - t, h - t
    out_c = np.array([0.0, 0.0, h / 2])
    # outer shell: top and four walls
    _convex_face(bld, [(-a, -b, h), (a, -b, h), (a, b, h), (-a, b, h)], out_c, 0, 0)
    _convex_face(bld, [(a, -b, 0), (a, b, 0), (a, b, h), (a, -b, h)], out_c, 0, 0)
    _convex_face(bld, [(-a, -b, 0), (-a, b, 0), (-a, b, h), (-a, -b, h)], out_c, 0, 0)
    _convex_face(bld, [(-a, b, 0), (a, b, 0), (a, b, h), (-a, b, h)], out_c, 0, 0)
    _convex_face(bld, [(-a, -b, 0), (a, -b, 0), (a, -b, h), (-a, -b, h)], out_c, 0, 0)
    # rim at z = 0: four trapezoids between the outer and the inner rectangle (normal -Z)
    rim_c = lambda x, y: np.array([x, y, t / 2])  # noqa: E731  a point inside the material above the rim
    _convex_face(bld, [(a, -b, 0), (a, b, 0), (ai, bi, 0), (ai, -bi, 0)], rim_c(a - t / 2, 0), 0, 0)
    _convex_face(bld, [(-a, -b, 0), (-a, b, 0), (-ai, bi, 0), (-ai, -bi, 0)], rim_c(-a + t / 2, 0), 0, 0)
    _convex_face(bld, [(-a, b, 0), (a, b, 0), (ai, bi, 0), (-ai, bi, 0)], rim_c(0, b - t / 2), 0, 0)
    _convex_face(bld, [(-a, -b, 0), (a, -b, 0), (ai, -bi, 0), (-ai, -bi, 0)], rim_c(0, -b + t / 2), 0, 0)
    # inner walls (normals point into the cavity) and the inner ceiling (normal -Z)
    _convex_face(bld, [(ai, -bi, 0), (ai, bi, 0), (ai, bi, hi), (ai, -bi, hi)], np.array([a - t / 2, 0, h / 2]), 0, 0)
    _convex_face(bld, [(-ai, -bi, 0), (-ai, bi, 0), (-ai, bi, hi), (-ai, -bi, hi)],
                 np.array([-a + t / 2, 0, h / 2]), 0, 0)
    _convex_face(bld, [(-ai, bi, 0), (ai, bi, 0), (ai, bi, hi), (-ai, bi, hi)], np.array([0, b - t / 2, h / 2]), 0, 0)
    _convex_face(bld, [(-ai, -bi, 0), (ai, -bi, 0), (ai, -bi, hi), (-ai, -bi, hi)],
                 np.array([0, -b + t / 2, h / 2]), 0, 0)
    _convex_face(bld, [(-ai, -bi, hi), (ai, -bi, hi), (ai, bi, hi), (-ai, bi, hi)], np.array([0, 0, h - t / 2]), 0, 0)
    return _finish(bld, ["lid"], ["paint"])


def floor_and_wall(floor: float = 0.5, wall_height: float = 0.6, margin: float = 0.3) -> FrozenMesh:
    """An open floor square ``[0, floor]^2`` at z = 0 (normal +Z) and a wall in the plane x = 0 facing it
    (normal +X), wider than the floor by ``margin`` on both sides. For AO with ray length R <= margin the wall
    acts as an infinite one: a floor point at distance x has AO = 1 - (acos(s) - s sqrt(1 - s^2)) / pi with
    s = min(x / R, 1) (cosine-weighted hemisphere). Not closed (W411 is expected)."""
    bld = _Builder()
    f = floor
    _convex_face(bld, [(0, 0, 0), (f, 0, 0), (f, f, 0), (0, f, 0)], np.array([f / 2, f / 2, -1.0]), 0, 0)
    _convex_face(bld, [(0, -margin, 0), (0, f + margin, 0), (0, f + margin, wall_height), (0, -margin, wall_height)],
                 np.array([-1.0, f / 2, wall_height / 2]), 0, 0)
    return _finish(bld, ["scene"], ["default"])


def wall_ao(x, distance: float):
    """Analytic AO next to an infinite wall (see ``floor_and_wall``)."""
    s = np.minimum(np.asarray(x, np.float64) / distance, 1.0)
    return 1.0 - (np.arccos(s) - s * np.sqrt(1.0 - s * s)) / math.pi


B2_SAMPLES = {"thin_lid": thin_lid, "floor_and_wall": floor_and_wall}


# ------------------------------------------------------------------ goldens

GOLDEN_RESOLUTION = 512
GOLDEN_PADDING = 4


def golden_record(name: str, device=None):
    """Pack and rasterise sample ``name`` the golden way. Returns (record dict, layout, maps).

    The record holds the packed mesh hash, the pack report and the sha256 of every raster map. Map
    hashes are only comparable on the golden device (lavapipe, internals 4.1).
    """
    from patina.mesh import raster, uv

    layout = uv.pack(SAMPLES[name](), GOLDEN_RESOLUTION, padding=GOLDEN_PADDING)
    maps = raster.rasterize(layout.mesh, GOLDEN_RESOLUTION, device=device)
    rep = layout.report()
    rec = {
        "sample": name,
        "resolution": GOLDEN_RESOLUTION,
        "padding": GOLDEN_PADDING,
        "packed_mesh_sha256": layout.mesh.content_hash(),
        "texel_density": rep["texel_density"],
        "islands": rep["islands"],
        "covered_texels": maps.covered_texels,
        "overlap_texels": maps.overlap_texels,
        "maps_sha256": maps.hashes(),
    }
    return rec, layout, maps


# ------------------------------------------------------------------ AO golden

AO_GOLDEN_RECIPE = Path(__file__).resolve().parents[2] / "tests" / "recipes_assets" / "ao_scene.asset"


def ao_golden_record(worker=None, use_cache: bool = False, seed: int = 0):
    """Bake the AO golden: ``tests/recipes_assets/ao_scene.asset`` at its atlas size (256 px) with its
    settings (64 samples, ray length 0.12 m), Cycles on the CPU. Returns (record dict, AssetState).
    ``seed`` other than 0 is for the test that shows the tolerance catches a different noise pattern."""
    import dataclasses

    from patina.mesh import bake, pipeline
    from patina.mesh.build import blender_version_string

    st = pipeline.prepare_file(str(AO_GOLDEN_RECIPE), bakes=[] if seed else ["ao"], worker=worker,
                               use_cache=use_cache)
    if seed:
        s = bake.AOSettings(samples=int(st.ir["mesh"]["bake_settings"]["ao_samples"]), seed=seed,
                            distance=float(st.ir["mesh"]["bake_settings"]["ao_distance"]))
        st.ao = bake.bake_ao(st.mesh, st.size, s, maps=st.maps, worker=worker, use_cache=use_cache)
    ao = st.ao.ao
    cov = st.maps["coverage"] > 0
    rec = {
        "recipe": "tests/recipes_assets/ao_scene.asset",
        "size": st.size,
        "settings": dataclasses.asdict(st.ao.settings),
        "packed_mesh_sha256": st.mesh.content_hash(),
        "covered_texels": int(cov.sum()),
        "filled_texels": st.ao.filled,
        "dropped_texels": st.ao.dropped,
        "mean": round(float(ao[cov].mean()), 6),
        "blender": blender_version_string(worker.blender if worker else None),
    }
    return rec, st
