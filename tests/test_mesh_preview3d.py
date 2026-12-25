"""3D contact sheet (patina/preview/mesh3d.py) on lavapipe, and the `patina sheet FILE.asset` / `patina bake`
commands. The sheets are checked by pixels the user would otherwise check by eye: the mesh is where the
camera says, normals read as normals, the texture shows, the ghost's boxes are drawn, overlaps are red."""

from __future__ import annotations

import json

import numpy as np
import pytest

from mesh_helpers import ASSETS, ROOT, blender_or_skip, cache_dir  # noqa: F401
from patina.mesh import uv
from patina.preview import mesh3d as M3
from patina.testing import mesh_samples

HEAD = 28           # title strip above the panels
W = 768             # sheet width: 3 x 256 px panels


@pytest.fixture(scope="module")
def lid():
    return uv.pack(mesh_samples.thin_lid(), 256, padding=4).mesh


def scene(mesh, **kw):
    return M3.Scene3D(mesh=M3.Mesh3D.from_frozen(mesh), atlas_size=256, **kw)


def panel(img, i, cols=3, px=W // 3):
    a = np.asarray(img.convert("RGB"), np.int32)
    ox, oy = (i % cols) * px, HEAD + (i // cols) * px
    return a[oy:oy + px, ox:ox + px]


def centre_pixel(img, i, mesh, view, px=W // 3, cols=3, mode="clay"):
    """The pixel of panel ``i`` where the top face's centre projects (camera as render_views builds it)."""
    sc = scene(mesh)
    lo, hi = sc.mesh.lo, sc.mesh.hi
    cam = M3.camera(view, (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2, (hi - lo) / 2)
    q = cam.project(np.array([[(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]]]), px)[0]
    p = panel(img, i, cols, px)
    return p[int(q[1]), int(q[0])]


def test_vertex_records(lid):
    m = M3.Mesh3D.from_frozen(lid)
    v = m.vertex_data()
    assert v.shape == (len(lid.triangles) * 3, M3.STRIDE) and v.dtype == np.float32
    assert np.allclose(v[:, 8:11].reshape(-1, 3, 3).sum(axis=1), 1)          # barycentric corners
    assert np.all(v[:, 11] == lid.tri_part.repeat(3) + 1)
    assert np.allclose(v[0::3, 0:3], lid.position[lid.triangles[:, 0]])
    flat = M3.Mesh3D(lid.position, lid.triangles).vertex_data()
    assert np.allclose(np.linalg.norm(flat[:, 3:6], axis=1), 1, atol=1e-5)


def test_cameras_frame_the_box():
    lo, hi = np.array([-0.3, -0.1, 0.0]), np.array([0.3, 0.1, 0.2])
    for view in M3.VIEWS:
        cam = M3.camera(view, (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2, (hi - lo) / 2)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        q = cam.project(corners, 512)
        assert q.min() >= 0 and q.max() <= 512, view
        assert (q.max(axis=0) - q.min(axis=0)).max() > 512 * 0.6, view          # fills the panel
    front = M3.camera("front", (lo + hi) / 2, 0.4, (hi - lo) / 2)
    a, b = front.project(np.array([[-0.3, 0, 0.1], [0.3, 0, 0.1]]), 512)
    assert b[0] > a[0] and abs(a[1] - b[1]) < 1e-6                             # +X to the right
    top = front.project(np.array([[0, 0, 0.2], [0, 0, 0.0]]), 512)
    assert top[0][1] < top[1][1]                                               # +Z up


@pytest.mark.parametrize("mode", M3.MODES + ("all",))
def test_every_mode_renders(lid, mode, gpu_device):
    sc = scene(lid, figure=True, texture=np.full((256, 256), 0.6, np.float32), texture_name="flat")
    sc.ghost = M3.Mesh3D(lid.position + np.float32([0.01, 0, 0]), lid.triangles)
    res = M3.render_views(sc, mode, width=W, device=gpu_device, title=f"test {mode}",
                          lines=[("a readout line", (200, 200, 200))])
    img = res.image
    cols, rows = (4, 2) if mode == "all" else (1, 1) if mode == "uv_layout" else (3, 2)
    px = W // cols if mode != "uv_layout" else W
    assert img.width == cols * px and img.height > HEAD + rows * px            # readout strip below
    for i in range(cols * rows):
        p = panel(img, i, cols, px)
        assert len(np.unique(p.reshape(-1, 3), axis=0)) > 20, (mode, i)        # not an empty panel
    assert res.ms["render"] > 0


def test_renders_are_deterministic(lid, gpu_device):
    a = M3.render_views(scene(lid), "wire", width=W, device=gpu_device).image
    b = M3.render_views(scene(lid), "wire", width=W, device=gpu_device).image
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_mesh_is_where_the_camera_says(lid, gpu_device):
    """The top view's centre pixel is the lid (clay), not the backdrop; normals show +Z as blue."""
    clay = M3.render_views(scene(lid), "clay", width=W, device=gpu_device).image
    c = centre_pixel(clay, 3, lid, "top")
    bg = panel(clay, 3)[4, W // 3 - 5]
    assert np.abs(c - bg).sum() > 60, (c, bg)
    nrm = M3.render_views(scene(lid), "normals", width=W, device=gpu_device).image
    n = centre_pixel(nrm, 3, lid, "top")
    assert n[2] > n[0] + 40 and n[2] > n[1] + 40 and abs(int(n[0]) - int(n[1])) < 12, n


def test_texture_shows_unlit(lid, gpu_device):
    dark = scene(lid, texture=np.zeros((256, 256), np.float32), texture_name="black")
    light = scene(lid, texture=np.ones((256, 256), np.float32), texture_name="white")
    a = M3.render_views(dark, "textured", width=W, device=gpu_device).image
    b = M3.render_views(light, "textured", width=W, device=gpu_device).image
    pa, pb = centre_pixel(a, 3, lid, "top"), centre_pixel(b, 3, lid, "top")
    assert pa.max() < 20 and pb.min() > 235, (pa, pb)


def test_ghost_boxes_and_labels(lid, gpu_device):
    def orange(img):
        a = np.asarray(img.convert("RGB"), np.int32)
        return int(((a[..., 0] > 220) & (a[..., 1] > 100) & (a[..., 1] < 180) & (a[..., 2] < 90)).sum())

    sc = scene(lid)
    sc.ghost = M3.Mesh3D(lid.position * np.float32(1.1), lid.triangles)
    with_ghost = M3.render_views(sc, "ghost", width=W, device=gpu_device).image
    without = M3.render_views(scene(lid), "ghost", width=W, device=gpu_device).image
    assert orange(with_ghost) > 500 and orange(without) < 50


def test_uv_layout_marks_overlap(lid, gpu_device):
    def red(img):
        a = np.asarray(img.convert("RGB"), np.int32)
        return int(((a[..., 0] > 200) & (a[..., 1] < 60) & (a[..., 2] < 60)).sum())

    clean = M3.render_views(scene(lid, overlap=np.ones((256, 256), np.uint32)), "uv_layout", width=512,
                            device=gpu_device).image
    ov = np.ones((256, 256), np.uint32)
    ov[100:140, 100:140] = 2
    bad = M3.render_views(scene(lid, overlap=ov), "uv_layout", width=512, device=gpu_device).image
    assert red(clean) < 20 and red(bad) > 1000


def test_preview_dilate_fills_only_the_gutter():
    from patina.mesh.cli_mesh import preview_dilate

    a = np.zeros((8, 8), np.float32)
    cov = np.zeros((8, 8), bool)
    a[3:5, 3:5] = 0.5
    cov[3:5, 3:5] = True
    out = preview_dilate(a, cov, rings=2)
    assert np.all(out[3:5, 3:5] == 0.5) and np.all(out[1:7, 1:7] == 0.5) and out[0, 0] == 0
    assert a[0, 0] == 0 and a[2, 2] == 0                                       # input untouched


def test_figure_is_1_8_m():
    f = M3.figure_mesh(1.0)
    assert f.hi[2] - f.lo[2] == pytest.approx(M3.FIGURE_HEIGHT, abs=0.05)
    assert f.lo[2] == pytest.approx(0, abs=1e-6)


# ------------------------------------------------------------------ CLI (Blender)


@pytest.mark.usefixtures("cache_dir")
def test_cli_sheet_and_bake(cache_dir, capsys):  # noqa: F811
    blender_or_skip()
    from PIL import Image

    from patina.cli import main

    out = cache_dir / "sheets"
    out.mkdir(parents=True, exist_ok=True)
    png = out / "lid.all.png"
    assert main(["sheet", str(ASSETS / "thin_lid.asset"), "--mode", "all", "--texture", "edge_convex",
                 "--width", "1024", "-o", str(png)]) == 0
    text = capsys.readouterr().out
    assert "edges: 24 sharp segments" in text and "wrote" in text
    img = Image.open(png)
    assert img.width == 1024 and img.height > 512
    assert main(["sheet", str(ASSETS / "crate_ghost.asset"), "--mode", "ghost", "--json",
                 "-o", str(out / "crate.ghost.png")]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] and doc["report"]["ghost"]["align_to"]["anchor"] == "bottom_center"
    assert (out / "crate.ghost.png").exists()
    bdir = out / "lid_bake"
    assert main(["bake", str(ASSETS / "thin_lid.asset"), "--maps", "edge_convex,edge_concave",
                 "-o", str(bdir), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    for name in ("edge_convex", "edge_concave"):
        arr = np.load(bdir / f"{name}.npy")
        assert arr.shape == (512, 512) and arr.max() <= 0.05 + 1e-7
        assert (bdir / f"{name}.png").exists()
    assert str(bdir / "coverage.png") in doc["files"]
    assert main(["bake", str(ASSETS / "thin_lid.asset"), "--maps", "rust"]) != 0
    capsys.readouterr()
    assert main(["sheet", str(ASSETS / "thin_lid.asset"), "--mode", "glossy", "-o", str(out / "x.png")]) != 0
