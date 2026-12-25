"""The wgpu UV-space raster (patina/mesh/raster.py): overlap, exactness, fill rule, goldens."""

from __future__ import annotations

import json

import numpy as np
import pytest

from mesh_helpers import ROOT, gap_between_islands, is_lavapipe, worker_sample
from patina.mesh import raster, uv
from patina.mesh.frozen import from_arrays
from patina.testing import mesh_samples

RES = 512
GOLDENS = ROOT / "tests" / "goldens" / "mesh_uv"


@pytest.fixture(scope="module")
def layouts():
    return {n: uv.pack(f(), RES, padding=4) for n, f in mesh_samples.SAMPLES.items()}


@pytest.fixture(scope="module")
def rasters(layouts, gpu_device):
    return {n: raster.rasterize(L.mesh, RES, device=gpu_device) for n, L in layouts.items()}


@pytest.fixture(params=list(mesh_samples.SAMPLES))
def case(request, layouts, rasters):
    return layouts[request.param], rasters[request.param]


# ------------------------------------------------------------------ overlap


def test_zero_uv_overlap_at_the_pack_resolution(case):
    L, r = case
    assert r.overlap_texels == 0 and r.warnings == []
    assert r.overlap.max() == 1
    # every covered texel has count 1, every gutter texel count 0
    assert np.array_equal(r.overlap == 1, r["coverage"] == 1)


@pytest.mark.parametrize("res, pad", [(256, 1), (1024, 2), (2048, 8)])
def test_zero_overlap_at_other_pack_sizes(gpu_device, res, pad):
    for f in mesh_samples.SAMPLES.values():
        L = uv.pack(f(), res, padding=pad)
        r = raster.rasterize(L.mesh, res, device=gpu_device)
        assert r.overlap_texels == 0
        assert gap_between_islands(r["island_id"], 2 * pad + 2) == 2 * pad + 2


def test_padding_keeps_islands_apart(case):
    """Island texels are at least 2 * padding + 1 gutter texels apart (each chart padded by xatlas)."""
    L, r = case
    assert gap_between_islands(r["island_id"], 12) >= 2 * L.settings.padding + 2


def test_worker_sample_has_zero_overlap(gpu_device):
    m = worker_sample()
    L = uv.pack(m, RES, padding=4)
    r = raster.rasterize(L.mesh, RES, device=gpu_device)
    assert r.overlap_texels == 0 and r.covered_texels > 0
    owner, count = raster.reference_owner(L.mesh, RES)
    assert int((count > 1).sum()) == 0
    assert np.array_equal(owner, r["triangle_id"])


def test_overlap_is_counted_and_warned(gpu_device):
    """Two triangles on the same UV spot: every shared texel counts 2 and W420 names one."""
    m = _quad_mesh(np.array([[2, 2], [12, 2], [12, 12], [2, 12]], np.float64), 16)
    a = m.arrays()
    a["uv"] = a["uv"].copy()
    a["uv"][3] = a["uv"][1]         # triangle 1 (0, 2, 3) now overlaps triangle 0 (0, 1, 2)
    m2 = from_arrays(a, m.header)
    r = raster.rasterize(m2, 16, device=gpu_device)
    assert r.overlap_texels > 0 and [w.code for w in r.warnings] == ["W420"]
    # the larger triangle number owns overlapped texels, whatever the scheduling
    assert set(np.unique(r["triangle_id"][r.overlap > 1]).tolist()) == {2}


# ------------------------------------------------------------------ exactness


def test_owner_matches_the_exact_reference(case):
    """Coverage is integer-exact (1/256-texel grid, 64-bit edge functions): bit for bit on any device."""
    L, r = case
    owner, count = raster.reference_owner(L.mesh, RES)
    assert np.array_equal(owner, r["triangle_id"])
    assert np.array_equal(count, r.overlap)


def test_positions_are_barycentric_at_texel_centres(case):
    L, r = case
    ref = raster.reference_maps(L.mesh, r["triangle_id"])
    cov = r["coverage"] == 1
    err = np.abs(r["position"][..., :3] - ref["position"])[cov].max()
    assert err < 1e-5, err
    assert (r["position"][..., 3] == 0).all()            # Vec3: W = 0


def test_positions_lie_on_their_triangle(case):
    """Independent of the reference: the point is inside the 3D triangle's plane and bounds."""
    L, r = case
    m = L.mesh
    ys, xs = np.nonzero(r["coverage"])
    t = r["triangle_id"][ys, xs].astype(np.int64) - 1
    p = m.position.astype(np.float64)[m.triangles[t]]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    q = r["position"][ys, xs, :3].astype(np.float64)
    assert np.abs(((q - p[:, 0]) * n).sum(axis=1)).max() < 1e-5
    assert (q >= p.min(axis=1) - 1e-5).all() and (q <= p.max(axis=1) + 1e-5).all()


def test_normals_are_unit_interpolated_split_normals(case):
    L, r = case
    ref = raster.reference_maps(L.mesh, r["triangle_id"])
    cov = r["coverage"] == 1
    n = r["normal_ws"][..., :3]
    assert np.abs(np.linalg.norm(n[cov], axis=1) - 1).max() < 1e-5
    assert np.abs(n - ref["normal_ws"])[cov].max() < 1e-5
    assert (n[~cov] == 0).all()


def test_ids_are_constant_per_triangle(case):
    L, r = case
    m = L.mesh
    cov = r["coverage"] == 1
    t = r["triangle_id"][cov].astype(np.int64) - 1
    assert np.array_equal(r["part_id"][cov], m.tri_part[t] + 1)
    assert np.array_equal(r["material_id"][cov], m.tri_material[t] + 1)
    assert np.array_equal(r["island_id"][cov], m.tri_island[t])
    for name in ("part_id", "material_id", "island_id", "triangle_id"):
        assert r[name].dtype == np.uint32 and (r[name][~cov] == 0).all()
    assert set(np.unique(r["coverage"]).tolist()) == {0.0, 1.0}


def test_every_triangle_with_texels_is_hit(case):
    L, r = case
    a = np.abs(uv.signed_uv_area(L.mesh, RES))
    hit = set(np.unique(r["triangle_id"]).tolist()) - {0}
    big = set((np.nonzero(a > 4.0)[0] + 1).tolist())      # > 4 texels of area must own a texel
    assert big <= hit


def _island_perimeter(m, size):
    """Length in texels of island boundary edges (edges used by one triangle of the island)."""
    tx = raster.vertex_texels(m, size)
    total = 0.0
    for i in np.unique(m.tri_island):
        edges: dict = {}
        for tri in m.triangles[m.tri_island == i]:
            for u, v in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                k = (min(u, v), max(u, v))
                edges[k] = edges.get(k, 0) + 1
        total += sum(np.linalg.norm(tx[u] - tx[v]) for (u, v), c in edges.items() if c == 1)
    return total


def test_coverage_matches_the_analytic_uv_area(case):
    L, r = case
    area = float(np.abs(uv.signed_uv_area(L.mesh, RES)).sum())
    per = _island_perimeter(L.mesh, RES)
    covered = r.covered_texels
    assert abs(covered - area) <= per, (covered, area, per)
    # much tighter in practice: within a small fraction of the perimeter
    assert abs(covered - area) <= 0.1 * per


def test_raster_is_deterministic(case, gpu_device):
    L, r = case
    r2 = raster.rasterize(L.mesh, RES, device=gpu_device)
    assert r2.hashes() == r.hashes()


def test_atlas_renders_at_other_sizes(layouts, gpu_device):
    """The layout is packed once and reused; at twice the size it covers about 4x the texels."""
    L = layouts["cylinder"]
    r1 = raster.rasterize(L.mesh, RES, device=gpu_device)
    r2 = raster.rasterize(L.mesh, 2 * RES, device=gpu_device)
    assert r2.overlap_texels == 0
    assert r2.covered_texels == pytest.approx(4 * r1.covered_texels, rel=0.02)


# ------------------------------------------------------------------ fill rule


def _quad_mesh(corners_px, size, extra_tris=None, uv_px=None):
    """A mesh whose UV corners are given in image texel coordinates (x right, y down)."""
    pts = np.asarray(corners_px if uv_px is None else uv_px, np.float64)
    n = len(pts)
    pos = np.concatenate([pts / size, np.zeros((n, 1))], axis=1).astype(np.float32)
    pos[:, 1] *= -1                                     # any 3D layout; ccw seen from +z below
    tris = np.array(extra_tris if extra_tris is not None else [[0, 1, 2], [0, 2, 3]], np.uint32)
    uvs = np.stack([pts[:, 0] / size, 1.0 - pts[:, 1] / size], axis=1).astype(np.float32)
    # orient 3D so every triangle is ccw seen from +z, normal +z
    p = pos.astype(np.float64)[tris]
    g = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2]
    nrm = np.tile(np.array([[0, 0, 1]], np.float32), (n, 1))
    if (g < 0).all():
        nrm[:, 2] = -1
    T = len(tris)
    return from_arrays({"position": pos, "normal": nrm, "triangles": tris,
                        "tri_part": np.zeros(T, np.uint32), "tri_material": np.zeros(T, np.uint32),
                        "uv": uvs, "xref": np.arange(n, dtype=np.uint32),
                        "tri_island": np.ones(T, np.uint32)})


def test_shared_edges_through_centres_are_covered_once(gpu_device):
    """A quad whose corners and diagonal sit exactly on texel centres: no gaps, no double hits."""
    size = 16
    m = _quad_mesh(np.array([[2.5, 2.5], [12.5, 2.5], [12.5, 12.5], [2.5, 12.5]]), size)
    r = raster.rasterize(m, size, device=gpu_device)
    assert r.overlap.max() == 1
    cov = r["coverage"] == 1
    # top-left rule on the outer box: top row y=2 and left column x=2 in, bottom y=12 and right x=12 out
    expect = np.zeros((size, size), bool)
    expect[2:12, 2:12] = True
    assert np.array_equal(cov, expect)
    # the diagonal (2.5,2.5)-(12.5,12.5) centres go to exactly one of the two triangles
    diag = r["triangle_id"][np.arange(2, 12), np.arange(2, 12)]
    assert len(set(diag.tolist())) == 1 and diag[0] != 0


def test_fan_around_a_centre_vertex(gpu_device):
    """Eight triangles around a vertex on a texel centre: every texel exactly once, no holes."""
    size = 16
    c = np.array([8.5, 8.5])
    ring = np.array([[3.5, 3.5], [8.5, 3.5], [13.5, 3.5], [13.5, 8.5],
                     [13.5, 13.5], [8.5, 13.5], [3.5, 13.5], [3.5, 8.5]])
    pts = np.concatenate([c[None], ring])
    tris = [[0, 1 + k, 1 + (k + 1) % 8] for k in range(8)]
    # image y down: (ring k, ring k+1) clockwise on screen -> pick order giving +z ccw in 3D
    m = _quad_mesh(None, size, extra_tris=tris, uv_px=pts)
    r = raster.rasterize(m, size, device=gpu_device)
    assert r.overlap.max() == 1
    expect = np.zeros((size, size), bool)
    expect[3:13, 3:13] = True
    assert np.array_equal(r["coverage"] == 1, expect)
    owner, count = raster.reference_owner(m, size)
    assert np.array_equal(owner, r["triangle_id"]) and count.max() == 1


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_fan_is_exact_at_2048(gpu_device, seed):
    """Off-grid random vertices, shared edges in every direction, products past 32 bits.

    A float edge function evaluated with fused multiply-adds covered such shared edges twice on the
    RTX 5080; the integer rule must give exactly one triangle per covered centre, equal to the
    reference, on every device.
    """
    size = 2048
    rng = np.random.default_rng(seed)
    k = 24
    ang = np.sort(rng.uniform(0, 2 * np.pi, k))
    rad = rng.uniform(300, 1000, k)
    c = rng.uniform(900, 1150, 2)
    ring = np.stack([c[0] + rad * np.cos(ang), c[1] + rad * np.sin(ang)], axis=1)
    pts = np.concatenate([c[None], ring])
    tris = [[0, 1 + i, 1 + (i + 1) % k] for i in range(k)]
    m = _quad_mesh(None, size, extra_tris=tris, uv_px=pts)
    r = raster.rasterize(m, size, device=gpu_device)
    assert r.overlap.max() == 1
    owner, count = raster.reference_owner(m, size)
    assert np.array_equal(owner, r["triangle_id"])
    # no holes inside the fan: every centre of the convex part near the middle is covered
    assert (r["coverage"][int(c[1]) - 100:int(c[1]) + 100, int(c[0]) - 100:int(c[0]) + 100] == 1).all()


def test_wide_multiply_matches_int64(gpu_device):
    """The WGSL 64-bit product and sign helpers against numpy int64 on edge-case operands."""
    import wgpu

    from patina.mesh.raster import _wgsl

    vals = np.array([0, 1, -1, 2, -2, 255, -256, 65535, 65536, -65536, 65537, (1 << 21) - 1,
                     -(1 << 21) + 1, 1 << 20, -(1 << 20), 1234567, -1234567, 2097151, -2097151],
                    np.int64)
    a, b = np.meshgrid(vals, vals)
    a, b = a.ravel(), b.ravel()
    c = np.roll(a, 3)
    d = np.roll(b, 5)
    code = _wgsl("uv_common.wgsl").replace("@group(0) @binding(0) var<uniform> P: Params;", "") \
        .replace("@group(0) @binding(1) var<storage, read> uvs: array<vec2<i32>>;", "") \
        .replace("@group(0) @binding(2) var<storage, read> tris: array<vec4<u32>>;", "") + """
@group(0) @binding(0) var<storage, read> inp: array<vec4<i32>>;
@group(0) @binding(1) var<storage, read_write> outp: array<vec4<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= arrayLength(&inp)) { return; }
    let v = inp[g.x];
    let m = mul_wide(v.x, v.y);
    let s = sub_wide(m, mul_wide(v.z, v.w));
    outp[g.x] = vec4<u32>(m.x, m.y, bitcast<u32>(sign_wide(s)), 0u);
}
"""
    d_ = gpu_device
    inp = np.stack([a, b, c, d], axis=1).astype(np.int32)
    n = len(inp)
    bi = d_.create_buffer_with_data(data=inp.tobytes(), usage=wgpu.BufferUsage.STORAGE)
    bo = d_.create_buffer(size=n * 16, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
    mod = d_.create_shader_module(code=code)
    pipe = d_.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": "main"})
    bg = d_.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
        {"binding": 0, "resource": {"buffer": bi}}, {"binding": 1, "resource": {"buffer": bo}}])
    enc = d_.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe)
    cp.set_bind_group(0, bg)
    cp.dispatch_workgroups((n + 63) // 64)
    cp.end()
    d_.queue.submit([enc.finish()])
    out = np.frombuffer(d_.queue.read_buffer(bo), np.uint32).reshape(n, 4)
    prod = (out[:, 1].astype(np.uint64) << np.uint64(32)) | out[:, 0].astype(np.uint64)
    assert np.array_equal(prod.view(np.int64), a * b)
    assert np.array_equal(out[:, 2].view(np.int32), np.sign(a * b - c * d))


def test_coverage_does_not_depend_on_uv_winding(gpu_device):
    size = 16
    pts = np.array([[2.25, 3.0], [13.0, 4.5], [6.5, 14.0]])
    m1 = _quad_mesh(None, size, extra_tris=[[0, 1, 2]], uv_px=pts)
    m2 = _quad_mesh(None, size, extra_tris=[[0, 2, 1]], uv_px=pts)
    r1 = raster.rasterize(m1, size, device=gpu_device)
    r2 = raster.rasterize(m2, size, device=gpu_device)
    assert np.array_equal(r1["coverage"], r2["coverage"]) and r1.covered_texels > 20


def test_zero_area_uv_triangle_covers_nothing(gpu_device):
    size = 16
    pts = np.array([[2.5, 2.5], [8.5, 8.5], [12.5, 12.5]])     # collinear through centres
    m = _quad_mesh(None, size, extra_tris=[[0, 1, 2]], uv_px=np.concatenate([pts[:2], [[12.5, 2.5]]]))
    a = m.arrays()
    a["uv"] = np.stack([pts[:, 0] / size, 1 - pts[:, 1] / size], axis=1).astype(np.float32)
    r = raster.rasterize(from_arrays(a, m.header), size, device=gpu_device)
    assert r.covered_texels == 0


def test_raster_errors(layouts, gpu_device):
    m = mesh_samples.cylinder()
    with pytest.raises(raster.RasterError) as e:
        raster.rasterize(m, RES, device=gpu_device)
    assert e.value.diagnostics[0].code == "E435"
    for bad in (8, 8192, 100.0):
        with pytest.raises(raster.RasterError) as e:
            raster.rasterize(layouts["cylinder"].mesh, bad, device=gpu_device)
        assert e.value.diagnostics[0].code == "E434"


# ------------------------------------------------------------------ fields for the evaluator


def test_maps_feed_the_evaluator(rasters, gpu_device):
    """The maps are internals 3 fields: they upload as feeds and come back bit-identical."""
    from patina.core.evaluator import Evaluator

    r = rasters["beveled_box_pair"]
    ev = Evaluator(gpu_device)
    nodes = [{"id": "m", "type": "__feed__", "inputs": {}, "params": {}},
             {"id": "s", "type": "add", "inputs": {"a": "m.position", "b": "m.position"}, "params": {}}]
    outputs = {n: f"m.{n}" for n in raster.MAP_TYPES} | {"twice": "s.out"}
    doc = {"patina_ir": 1, "kind": "material", "seed": 1, "wrap": True, "nodes": nodes,
           "outputs": outputs}
    res = ev.evaluate(doc, size=(RES, RES), feeds={"m": r.feeds()})
    for n, t in raster.MAP_TYPES.items():
        assert res.types[n] == t
        assert np.array_equal(res.fields[n], r[n]), n
    assert res.types["twice"] == "Vec3"
    assert np.allclose(res.fields["twice"][..., :3], 2 * r["position"][..., :3])


# ------------------------------------------------------------------ goldens


@pytest.mark.parametrize("name", list(mesh_samples.SAMPLES))
def test_goldens(name, gpu_device, gpu_adapter):
    golden = json.loads((GOLDENS / f"{name}.json").read_text())
    rec, layout, maps = mesh_samples.golden_record(name, device=gpu_device)
    assert rec["packed_mesh_sha256"] == golden["packed_mesh_sha256"]
    assert rec["islands"] == golden["islands"]
    assert rec["texel_density"] == golden["texel_density"]
    assert rec["overlap_texels"] == golden["overlap_texels"] == 0
    for n in raster.MAP_TYPES:
        assert (GOLDENS / name / f"{n}.png").exists()
    if not is_lavapipe(gpu_adapter):
        # other devices agree within tolerance only (internals 3.3); ids and coverage stay exact
        assert rec["covered_texels"] == golden["covered_texels"]
        return
    assert rec["maps_sha256"] == golden["maps_sha256"]
    assert rec["covered_texels"] == golden["covered_texels"]


def test_preview_images(rasters, layouts, tmp_path):
    paths = raster.save_previews(rasters["cylinder"], tmp_path, layouts["cylinder"].mesh)
    from PIL import Image

    assert [p.name for p in paths] == [f"{n}.png" for n in raster.MAP_TYPES]
    for p in paths:
        im = Image.open(p)
        assert im.size == (RES, RES)
