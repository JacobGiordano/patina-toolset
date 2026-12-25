"""Atlas normals on a dome whose UV islands are sheared, mirrored and rotated.

A spherical cap (no Blender: built in numpy, rasterised by patina.mesh.raster) is cut into four UV
islands, one per quadrant:

1. plain (uniform scale),
2. sheared (u picks up 0.6 of y),
3. mirrored (u = -x),
4. sheared, mirrored and rotated 90 degrees.

A height field defined in world space (metres) is sampled on the atlas's position map, turned into a
tangent-space normal map by the atlas path (``atlas_normal`` directly, and through the layer stack's
finalize), and then decoded the way the Remix runtime does it (``genTangSpace``: T from dP/du
orthogonalised against the interpolated normal, B = sign(dot(N x T, dP/dv')) * normalize(N x T),
normal = T x + B y + N z). The decoded world normal must match the analytic normal of the displaced
surface on every island; the sheared and mirrored islands must be as good as the plain one. A
negative control shows the check catches a frame that ignores the mirror.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from patina.core.evaluator import get_evaluator
from patina.mesh import raster
from patina.mesh.frozen import from_arrays
from patina.tex.atlas import AtlasContext, frame_maps

SIZE = 512
R = 0.5            # sphere radius (m)
EXT = 0.35         # the cap covers x, y in [-EXT, EXT]
GRID = 20          # quads per island edge
A = 0.002          # height amplitude (m)
LAM = 0.12         # wavelength (m)


# --------------------------------------------------------------------------- the mesh


def _island_uv_maps():
    s = 1.0
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    return {
        1: ("plain", s * np.eye(2)),
        2: ("sheared", s * np.array([[1.0, 0.6], [0.0, 1.0]])),
        3: ("mirrored", s * np.array([[-1.0, 0.0], [0.0, 1.0]])),
        4: ("sheared, mirrored, rotated 90", rot @ (s * np.array([[-1.0, 0.5], [0.0, 1.0]]))),
    }


ISLANDS = _island_uv_maps()


def _zc() -> float:
    return math.sqrt(R * R - 2 * EXT * EXT)      # the cap's rim corner sits at z = 0


def sphere(x, y):
    z = np.sqrt(R * R - x * x - y * y) - _zc()
    n = np.stack([x, y, z + _zc()], -1) / R
    return z, n


def dome_mesh():
    """Four quadrant islands, each a GRID x GRID grid with its own vertices (UV seams on the axes)."""
    quads = {1: (-EXT, 0.0, -EXT, 0.0), 2: (0.0, EXT, -EXT, 0.0), 3: (-EXT, 0.0, 0.0, EXT), 4: (0.0, EXT, 0.0, EXT)}
    cells = {1: (0.0, 0.0), 2: (0.5, 0.0), 3: (0.0, 0.5), 4: (0.5, 0.5)}
    pos, nrm, uvs, tris, isl = [], [], [], [], []
    for i, (x0, x1, y0, y1) in quads.items():
        g = np.linspace(0.0, 1.0, GRID + 1)
        X, Y = np.meshgrid(x0 + (x1 - x0) * g, y0 + (y1 - y0) * g, indexing="xy")
        Z, N = sphere(X, Y)
        M = ISLANDS[i][1]
        q = np.stack([X - (x0 + x1) / 2, Y - (y0 + y1) / 2], -1) @ M.T
        lo, hi = q.reshape(-1, 2).min(0), q.reshape(-1, 2).max(0)
        k = 0.42 / (hi - lo).max()                       # uniform: shear and mirror survive
        cu, cv = cells[i]
        uv = (q - lo) * k + np.array([cu + 0.04, cv + 0.04])
        base = len(pos) and sum(len(p) for p in pos)
        pos.append(np.stack([X, Y, Z], -1).reshape(-1, 3))
        nrm.append(N.reshape(-1, 3))
        uvs.append(uv.reshape(-1, 2))
        W = GRID + 1
        for r in range(GRID):
            for c in range(GRID):
                a, b, d, e = r * W + c, r * W + c + 1, (r + 1) * W + c, (r + 1) * W + c + 1
                tris += [(base + a, base + b, base + e), (base + a, base + e, base + d)]   # ccw from +z
                isl += [i, i]
    P = np.concatenate(pos).astype(np.float32)
    arrays = {
        "position": P, "normal": np.concatenate(nrm).astype(np.float32),
        "triangles": np.array(tris, np.uint32), "tri_part": np.zeros(len(tris), np.uint32),
        "tri_material": np.zeros(len(tris), np.uint32),
        "sharp_segments": np.zeros((0, 6), np.float32), "sharp_convex": np.zeros(0, np.uint32),
        "sharp_part": np.zeros(0, np.uint32), "sharp_normals": np.zeros((0, 6), np.float32),
        "uv": np.concatenate(uvs).astype(np.float32), "xref": np.arange(len(P), dtype=np.uint32),
        "tri_island": np.array(isl, np.uint32),
    }
    header = {"frozen_mesh": 1, "units": "m", "up": "+Z", "handedness": "right", "winding": "ccw",
              "edge_angle_deg": 30.0, "parts": ["dome"], "materials": ["default"],
              "counts": {"V": len(P), "T": len(tris), "E": 0}, "blender": "numpy fixture"}
    return from_arrays(arrays, header)


# --------------------------------------------------------------------------- the height and the expected normal


def height(p):
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    k = 2 * math.pi / LAM
    return A * (np.sin(k * x) * np.cos(k * y) + 0.5 * np.sin(1.3 * k * z + 0.4))


def grad_height(p):
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    k = 2 * math.pi / LAM
    return A * np.stack([k * np.cos(k * x) * np.cos(k * y), -k * np.sin(k * x) * np.sin(k * y),
                         0.5 * 1.3 * k * np.cos(1.3 * k * z + 0.4)], -1)


def expected_normal(p, n):
    """Normal of the surface displaced by h along n: n - (the tangential part of grad h), to first order."""
    g = grad_height(p)
    gt = g - n * (g * n).sum(-1, keepdims=True)
    v = n - gt
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def gen_tang_space_decode(n_ts, rawT, rawB, N, honour_mirror=True):
    """World normal from a tangent-space normal the way the runtime builds its frame per triangle."""
    N = N / np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-30)
    t = rawT - N * (rawT * N).sum(-1, keepdims=True)
    T = t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-30)
    nxt = np.cross(N, T)
    # without the mirror sign: the sign of an unmirrored island everywhere (v' runs down the image)
    s = np.where((nxt * rawB).sum(-1, keepdims=True) < 0, -1.0, 1.0) if honour_mirror else -1.0
    B = s * nxt / np.maximum(np.linalg.norm(nxt, axis=-1, keepdims=True), 1e-30)
    w = T * n_ts[..., 0:1] + B * n_ts[..., 1:2] + N * n_ts[..., 2:3]
    return w / np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-30)   # gutter: N = 0


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1.0, 1.0)))


# --------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def dome(gpu_device):
    mesh = dome_mesh()
    maps = raster.rasterize(mesh, SIZE, device=gpu_device)
    m = {k: np.asarray(v) for k, v in maps.maps.items()}
    m.update(frame_maps(mesh, maps, SIZE))
    isl = m["island_id"].astype(np.uint32)
    for i in ISLANDS:
        assert (isl == i).sum() > 5000, f"island {i} ({ISLANDS[i][0]}) did not rasterise"
    pos = m["position"][..., :3].astype(np.float64)
    nws = m["normal_ws"][..., :3].astype(np.float64)
    h = height(pos).astype(np.float32)
    h[isl == 0] = 0.0
    # texel density: the plain island's (texels per metre along x)
    density = float(1.0 / np.median(np.linalg.norm(m["frame_t"][isl == 1][:, :3], axis=-1)))
    ctx = AtlasContext(texel_density=density, coverage=(isl > 0).astype(np.float32), island_id=isl)
    return {"mesh": mesh, "maps": m, "isl": isl, "pos": pos, "nws": nws, "h": h, "ctx": ctx}


def _vec4(a):
    out = np.zeros(a.shape[:2] + (4,), np.float32)
    out[..., :3] = a[..., :3]
    return out


def _interior(isl, i, k=2):
    """Texels of island i at least k texels (4-neighbour steps) inside it."""
    m = isl == i
    for _ in range(k):
        m = m & np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)
    return m


def _errors(d, n_ts, honour_mirror=True):
    m = d["maps"]
    world = gen_tang_space_decode(n_ts[..., :3].astype(np.float64), m["frame_t"][..., :3].astype(np.float64),
                                  m["frame_b"][..., :3].astype(np.float64), d["nws"], honour_mirror)
    nexp = expected_normal(d["pos"], d["nws"] / np.linalg.norm(d["nws"], axis=-1, keepdims=True).clip(1e-30))
    return angle_deg(world, nexp)


def _kernel_normal(d):
    ev = get_evaluator()[0]
    m = d["maps"]
    feeds = {"h": {"out": (d["h"], "Gray")}, "t": {"out": (_vec4(m["frame_t"]), "Vec3")},
             "b": {"out": (_vec4(m["frame_b"]), "Vec3")}, "n": {"out": (_vec4(m["normal_ws"]), "Vec3")}}
    doc = {"patina_ir": 1, "wrap": False, "seed": 0,
           "nodes": [{"id": k, "type": "__feed__"} for k in feeds] +
                    [{"id": "nm", "type": "atlas_normal", "params": {},
                      "inputs": {"height": "h.out", "frame_t": "t.out", "frame_b": "b.out", "normal_ws": "n.out"}}],
           "outputs": {"o": "nm.out"}}
    return ev.evaluate(doc, size=(SIZE, SIZE), feeds=feeds, atlas=d["ctx"], allow_internal=True).fields["o"]


# --------------------------------------------------------------------------- the tests


def test_dome_islands_are_sheared_and_mirrored(dome):
    """The fixture is what it claims: islands 3 and 4 are mirrored in UV, 2 and 4 are sheared."""
    m, isl = dome["maps"], dome["isl"]
    for i, (name, M) in ISLANDS.items():
        sel = _interior(isl, i)
        T = m["frame_t"][sel][:, :3].astype(np.float64)
        B = m["frame_b"][sel][:, :3].astype(np.float64)
        N = dome["nws"][sel]
        handed = np.sign((np.cross(T, B) * N).sum(-1))
        cosang = (T * B).sum(-1) / (np.linalg.norm(T, axis=-1) * np.linalg.norm(B, axis=-1))
        mirrored = np.linalg.det(M) < 0
        # image y runs down, so an unmirrored island has dP/dx x dP/dy pointing into the surface
        assert np.all(handed == (1 if mirrored else -1)), name
        assert (np.abs(np.median(cosang)) > 0.3) == ("sheared" in name), (name, np.median(cosang))


def test_dome_normals_decode_to_the_analytic_normal(dome):
    """The exit test: atlas_normal, decoded with the runtime's frame, gives the displaced surface's
    normal on every island; sheared and mirrored islands are as good as the plain one."""
    n_ts = _kernel_normal(dome)
    err = _errors(dome, n_ts)
    isl = dome["isl"]
    tilt = angle_deg(expected_normal(dome["pos"], dome["nws"] / np.linalg.norm(dome["nws"], axis=-1,
                                                                                keepdims=True).clip(1e-30)),
                     dome["nws"] / np.linalg.norm(dome["nws"], axis=-1, keepdims=True).clip(1e-30))
    assert np.percentile(tilt[isl > 0], 90) > 3.0           # the bumps really tilt the normal
    stats = {}
    for i, (name, _) in ISLANDS.items():
        inner = _interior(isl, i, 2)
        edge = (isl == i) & ~inner
        stats[name] = (float(err[inner].mean()), float(np.percentile(err[inner], 99)),
                       float(np.percentile(err[edge], 90)), float(np.percentile(err[edge], 99)))
    plain = stats["plain"]
    for name, (mean, p99, rim90, rim99) in stats.items():
        assert mean < 0.15 and p99 < 0.5, (name, stats)
        # the island rim uses one-sided differences; at the cap's steep corners (74 degrees, coarse
        # facets) they pick up the curvature: a few degrees on single texels, not a frame error
        assert rim90 < 1.0 and rim99 < 3.0, (name, stats)
        assert mean < 2.0 * plain[0] + 0.05, (name, stats)


def test_dome_normals_through_the_layer_stack(dome):
    """The same through material(wrap=False): the stack's finalize derives the normal from the final
    height (metres) on the mesh's frame and gutter-fills it."""
    ev = get_evaluator()[0]
    m = dome["maps"]
    feeds = {"h": {"out": (dome["h"], "Gray")},
             "mesh:frame_t": {"out": (_vec4(m["frame_t"]), "Vec3")},
             "mesh:frame_b": {"out": (_vec4(m["frame_b"]), "Vec3")},
             "mesh:normal_ws": {"out": (_vec4(m["normal_ws"]), "Vec3")},
             "mesh:coverage": {"out": (m["coverage"].astype(np.float32), "Gray")}}
    doc = {"patina_ir": 1, "kind": "asset", "wrap": False, "seed": 0,
           "atlas_feeds": ["mesh:coverage", "mesh:frame_b", "mesh:frame_t", "mesh:normal_ws"],
           "nodes": [{"id": k, "type": "__feed__"} for k in feeds] + [
               {"id": "c", "type": "const_color", "params": {"value": [0.5, 0.5, 0.5]}, "inputs": {}},
               {"id": "s", "type": "surface", "params": {}, "inputs": {"albedo": "c.out", "height": "h.out"}},
               {"id": "m", "type": "material", "params": {"relief": 0.01, "wrap": False, "ao_radius": 0.05},
                "inputs": {"stack": "s.out"}}],
           "outputs": {"normal": "m.normal", "height": "m.height"}}
    res = ev.evaluate(doc, size=(SIZE, SIZE), feeds=feeds, atlas=dome["ctx"])
    n_ts = res.fields["normal"]
    err = _errors(dome, n_ts)
    isl = dome["isl"]
    for i, (name, _) in ISLANDS.items():
        inner = _interior(isl, i, 2)
        assert err[inner].mean() < 0.15 and np.percentile(err[inner], 99) < 0.5, name
    # gutter-filled: every gutter texel holds a unit normal taken from a covered texel
    gut = isl == 0
    assert np.allclose(np.linalg.norm(n_ts[gut][:, :3], axis=-1), 1.0, atol=1e-4)
    assert res.material["height_units"] == "metres"
    lo, hi = res.material["height_range"]
    covered = dome["h"][isl > 0]
    assert abs(lo - covered.min()) < 1e-6 and abs(hi - covered.max()) < 1e-6


def test_ignoring_the_mirror_is_caught(dome):
    """Negative control: decoding with B = N x T on every island (no mirror sign) breaks the mirrored
    islands by many degrees, so the checks above would see a frame bug."""
    n_ts = _kernel_normal(dome)
    err = _errors(dome, n_ts, honour_mirror=False)
    isl = dome["isl"]
    for i, (name, M) in ISLANDS.items():
        inner = _interior(isl, i, 2)
        if np.linalg.det(M) < 0:
            assert np.percentile(err[inner], 90) > 3.0, name
        else:
            assert err[inner].mean() < 0.15, name


# --------------------------------------------------------------------------- the 3D sheet decodes like the runtime


def test_sheet_frame_matches_the_runtime_frame(dome, gpu_device):
    """patina sheet --mode material_normals decodes a normal map with the same per-triangle frame as
    the runtime emulation above, mirrored and turned islands included: a constant tilted tangent-space
    normal lands on the same world normal (as n * 0.5 + 0.5) in the GPU render as in numpy."""
    from patina.preview import mesh3d as M3

    mesh = dome["mesh"]
    rt, rb = M3.raw_frames(mesh.position.astype(np.float64)[mesh.triangles.astype(np.int64)],
                           mesh.uv.astype(np.float64)[mesh.triangles.astype(np.int64)])
    from patina.tex.atlas import triangle_frames

    ft, fb = triangle_frames(mesh, SIZE)
    unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)  # noqa: E731
    assert np.allclose(rt, unit(ft), atol=1e-6) and np.allclose(rb, unit(fb), atol=1e-6)

    n_ts = np.array([0.35, -0.25, 0.0])
    n_ts[2] = math.sqrt(1 - n_ts[0] ** 2 - n_ts[1] ** 2)
    nmap = np.zeros((SIZE, SIZE, 4), np.float32)
    nmap[..., :3] = n_ts
    sc = M3.Scene3D(mesh=M3.Mesh3D.from_frozen(mesh),
                    material={"albedo": np.full((SIZE, SIZE, 3), 0.5, np.float32), "normal": nmap})
    r = M3.MeshRenderer.for_device(gpu_device)
    px = 512
    img, cam = M3.render_panel(r, sc, "material_normals", "top", px)
    for i, (name, _) in ISLANDS.items():
        sx = -1 if i in (1, 3) else 1
        sy = -1 if i in (1, 2) else 1
        x, y = 0.6 * EXT * sx, 0.6 * EXT * sy
        z, n = sphere(np.array(x), np.array(y))
        p = np.array([[x, y, float(z)]])
        u, v = cam.project(p, px)[0]
        got = img[int(round(v)), int(round(u)), :3].astype(np.float64) / 255.0
        tri = _triangle_at(mesh, i, x, y)
        want = gen_tang_space_decode(n_ts[None], ft[tri][None], fb[tri][None], np.asarray(n)[None])[0] * 0.5 + 0.5
        assert np.abs(got - want).max() < 0.03, (name, got, want)
        wrong = gen_tang_space_decode(n_ts[None], ft[tri][None], fb[tri][None], np.asarray(n)[None],
                                      honour_mirror=False)[0] * 0.5 + 0.5
        if np.linalg.det(ISLANDS[i][1]) < 0:      # the check can see a missing mirror sign
            assert np.abs(wrong - want).max() > 0.1, name


def _triangle_at(mesh, island, x, y):
    """The triangle of ``island`` whose xy projection contains (x, y)."""
    P = mesh.position.astype(np.float64)
    for t in np.nonzero(mesh.tri_island == island)[0]:
        a, b, c = P[mesh.triangles[t], :2]
        d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        l1 = ((b[0] - x) * (c[1] - y) - (b[1] - y) * (c[0] - x)) / d
        l2 = ((c[0] - x) * (a[1] - y) - (c[1] - y) * (a[0] - x)) / d
        if min(l1, l2, 1 - l1 - l2) >= -1e-9:
            return t
    raise AssertionError("no triangle")
