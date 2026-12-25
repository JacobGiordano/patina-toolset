"""Capture ghost and align_to (patina/mesh/ghost.py, recipe capture()/align_to()): reading the USD in the
worker, units, the bounding-box readout, warnings, and the recipe language ("ghost reports the
bounding-box difference")."""

from __future__ import annotations

import numpy as np
import pytest

from mesh_helpers import ASSETS, ROOT, blender_or_skip, cache_dir  # noqa: F401
from patina.core.diagnostics import format_text
from patina.lang.asset import compile_asset
from patina.mesh import ghost as G

FIXTURE = ROOT / "tests" / "data" / "ghost_crate.usda"
CRATE = "/RootNode/meshes/mesh_0123456789ABCDEF/mesh"
DECAL = "/RootNode/meshes/mesh_FEDCBA9876543210/decal"
# the crate prim in Fallout 4 units: x -8.4..35, y -21..0, z 0..20.3; 70 units per metre
CRATE_LO = np.array([-8.4, -21.0, 0.0]) / 70
CRATE_HI = np.array([35.0, 0.0, 20.3]) / 70


@pytest.fixture(scope="module")
def worker():
    blender_or_skip()
    from patina.mesh.client import Worker

    w = Worker()
    w.start()
    yield w
    w.close()
    assert not w.alive()


# ------------------------------------------------------------------ pure numbers (no Blender)


def _ghost(lo, hi, path="g.usda"):
    lo, hi = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
    pts = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], np.float32)
    return G.Ghost(path=path, prim="/m", profile="metres", points=pts, triangles=np.zeros((0, 3), np.uint32), info={})


def test_anchor_points_and_offsets():
    lo, hi = np.array([-1.0, -2.0, 0.5]), np.array([1.0, 4.0, 1.5])
    assert np.allclose(G.anchor_point(lo, hi, "center"), [0, 1, 1])
    assert np.allclose(G.anchor_point(lo, hi, "bottom_center"), [0, 1, 0.5])
    assert np.allclose(G.anchor_point(lo, hi, "top_center"), [0, 1, 1.5])
    assert np.allclose(G.anchor_point(lo, hi, "min_corner"), lo)
    with pytest.raises(ValueError):
        G.anchor_point(lo, hi, "middle")
    off = G.align_offset([0, 0, 0], [1, 1, 1], [2, 3, 4], [3, 4, 6], "bottom_center")
    assert np.allclose(off, [2, 3, 4])
    off_xy = G.align_offset([0, 0, 0], [1, 1, 1], [2, 3, 4], [3, 4, 6], "bottom_center", "xy")
    assert np.allclose(off_xy, [2, 3, 0])
    off_c = G.align_offset([0, 0, 0], [1, 1, 1], [2, 3, 4], [3, 4, 6], "center", "z")
    assert np.allclose(off_c, [0, 0, 4.5])


def test_compare_reports_the_box_difference():
    g = _ghost([-0.3, -0.2, 0.0], [0.3, 0.2, 0.5])
    rep = G.compare([-0.31, -0.2, 0.0], [0.33, 0.2, 0.45], g)
    assert rep["size_difference"] == pytest.approx([0.04, 0.0, -0.05], abs=1e-6)
    assert rep["size_difference_pct"] == pytest.approx([6.67, 0.0, -10.0], abs=0.01)
    assert rep["min_difference"] == pytest.approx([-0.01, 0, 0], abs=1e-6)
    assert rep["max_difference"] == pytest.approx([0.03, 0, -0.05], abs=1e-6)
    assert rep["centre_difference"] == pytest.approx([0.01, 0, -0.025], abs=1e-6)
    assert rep["max_abs_box_difference"] == pytest.approx(0.05, abs=1e-6)
    assert rep["ghost_bottom_centre_from_pivot"] == pytest.approx([0, 0, 0], abs=1e-6)
    assert rep["mesh_bottom_centre_from_pivot"] == pytest.approx([0.01, 0, 0], abs=1e-6)
    assert rep["align_to"] is None
    # 10.0% is not over 10%: no W413; bottom centres 1 cm apart without align_to: W415
    assert [d.code for d in G.ghost_warnings(rep)] == ["W415"]
    w = G.ghost_warnings(rep)[0]
    assert w.data["suggested_offset"] == pytest.approx([-0.01, 0, 0], abs=1e-6)


def test_size_warning_and_aligned_report():
    g = _ghost([0, 0, 0], [1.0, 1.0, 1.0])
    rep = G.compare([0, 0, 0], [1.2, 1.0, 1.0], g)
    codes = [d.code for d in G.ghost_warnings(rep)]
    assert "W413" in codes
    rep2 = G.compare([-0.1, 0, 0], [1.1, 1.0, 1.0], g, applied=np.array([0.5, 0.5, 0.0]),
                     aligned={"anchor": "bottom_center", "axes": "xyz"})
    assert rep2["align_to"] == {"anchor": "bottom_center", "axes": "xyz", "offset": [0.5, 0.5, 0.0]}
    assert [d.code for d in G.ghost_warnings(rep2)] == ["W413"]     # aligned: no W415


# ------------------------------------------------------------------ recipe language (no Blender)


def comp(text: str):
    return compile_asset(text, str(ASSETS / "t.asset"))


BODY = 'b = box(size=(0.6, 0.3, 0.3), anchor="bottom_center")\n'


def test_capture_and_align_records():
    r = comp(BODY + f'g = capture("../data/ghost_crate.usda", prim="{CRATE}")\n'
             'prop = mesh(parts=[b])\nalign_to(g, anchor="center", axes="zx")\n')
    assert r.ok and r.mesh_ok, format_text(r.diagnostics)
    m = r.ir["mesh"]
    assert m["ghost"] == {"path": "../data/ghost_crate.usda", "prim": CRATE, "profile": "remix:fallout4"}
    assert m["align"] == {"anchor": "center", "axes": "xz"}
    r2 = comp(BODY + 'prop = mesh(parts=[b])\n')
    assert "ghost" not in r2.ir["mesh"] and "align" not in r2.ir["mesh"]


@pytest.mark.parametrize("src,code", [
    ('g = capture("../data/missing.usda")\n', "E414"),
    ('g = capture("../data/ghost_crate.obj")\n', "E414"),
    ('g = capture("../data/ghost_crate.usda", prim="RootNode/x")\n', "E414"),
    ('g = capture("../data/ghost_crate.usda", profile="unreal")\n', "E205"),
    ('g = capture("../data/ghost_crate.usda")\nh = capture("../data/ghost_crate.usda")\n', "E415"),
    ('g = capture("../data/ghost_crate.usda")\nalign_to(g)\nalign_to(g)\n', "E415"),
    ('g = capture("../data/ghost_crate.usda")\nalign_to(g, anchor="middle")\n', "E205"),
    ('g = capture("../data/ghost_crate.usda")\nalign_to(g, axes="xw")\n', "E205"),
    ('align_to(b)\n', "E204"),
])
def test_capture_diagnostics(src, code):
    r = comp(BODY + src + 'prop = mesh(parts=[b])\n')
    assert code in [d.code for d in r.diagnostics], format_text(r.diagnostics)
    d = next(d for d in r.diagnostics if d.code == code)
    assert d.span is not None


def test_align_to_inside_def():
    r = comp(BODY + 'g = capture("../data/ghost_crate.usda")\ndef f(x):\n    y = align_to(x)\n    return 1\n'
             'z = f(g)\nprop = mesh(parts=[b])\n')
    assert "E415" in [d.code for d in r.diagnostics], format_text(r.diagnostics)


def test_bake_settings_in_the_mesh_record():
    r = comp(BODY + 'prop = mesh(parts=[b], bake=["ao"], ao_distance=0.3, ao_samples=32, edge_max=0.02)\n')
    assert r.ok, format_text(r.diagnostics)
    assert r.ir["mesh"]["bake_settings"] == {"ao_distance": 0.3, "ao_samples": 32, "edge_max": 0.02}
    bad = comp(BODY + 'prop = mesh(parts=[b], ao_samples=0)\n')
    assert not bad.mesh_ok


# ------------------------------------------------------------------ reading USD (Blender's pxr)


@pytest.mark.usefixtures("cache_dir")
def test_load_the_crate_prim(worker):
    g = G.load_ghost(FIXTURE, CRATE, worker=worker, use_cache=False)
    assert g.prim == CRATE and g.warnings == []
    assert np.allclose(g.lo, CRATE_LO, atol=1e-6) and np.allclose(g.hi, CRATE_HI, atol=1e-6)
    assert g.triangles.dtype == np.uint32 and len(g.triangles) == 12
    assert g.info["up_axis"] == "Z" and g.info["mesh_prim_count"] == 2
    m = G.load_ghost(FIXTURE, CRATE, profile="metres", worker=worker, use_cache=False)
    assert np.allclose(m.hi, CRATE_HI * 70, atol=1e-4)


@pytest.mark.usefixtures("cache_dir")
def test_default_prim_warns_when_there_are_several(worker):
    g = G.load_ghost(FIXTURE, worker=worker, use_cache=False)
    assert g.prim == CRATE
    w = [d for d in g.warnings if d.code == "W414"]
    assert w and DECAL in w[0].hint


@pytest.mark.usefixtures("cache_dir")
def test_unreadable_ghosts(worker, cache_dir):  # noqa: F811
    with pytest.raises(G.GhostError) as e:
        G.load_ghost(FIXTURE, "/RootNode/nothing", worker=worker, use_cache=False)
    assert e.value.diagnostic.code == "E414" and CRATE in e.value.diagnostic.message
    with pytest.raises(G.GhostError):
        G.load_ghost(FIXTURE, "/RootNode/meshes", worker=worker, use_cache=False)    # not a Mesh
    with pytest.raises(G.GhostError):
        G.load_ghost(cache_dir / "missing.usda", worker=worker)
    cache_dir.mkdir(parents=True, exist_ok=True)
    junk = cache_dir / "junk.usda"
    junk.write_text("this is not usd\n")
    with pytest.raises(G.GhostError):
        G.load_ghost(junk, worker=worker, use_cache=False)
    with pytest.raises(G.GhostError):
        G.load_ghost(FIXTURE, profile="unreal", worker=worker)
    assert worker.alive()


@pytest.mark.usefixtures("cache_dir")
def test_ghost_cache(worker, monkeypatch):
    a = G.load_ghost(FIXTURE, CRATE, worker=worker)
    from patina.mesh import client

    def boom(*args, **kw):
        raise AssertionError("the worker was called")

    monkeypatch.setattr(client.Worker, "call", boom)
    b = G.load_ghost(FIXTURE, CRATE, worker=worker)
    assert np.array_equal(a.points, b.points) and np.array_equal(a.triangles, b.triangles)


@pytest.mark.usefixtures("cache_dir")
def test_crate_recipe_aligns_and_reports(gpu_device):
    """crate_ghost.asset: align_to moves the crate's bottom centre onto the capture's; the readout holds
    the bounding-box difference per axis."""
    blender_or_skip()
    from patina.mesh import pipeline as PL

    st = PL.prepare_file(str(ASSETS / "crate_ghost.asset"), raster=False)
    assert st.ghost is not None and st.ghost_report is not None
    rep = st.ghost_report
    gb = G.anchor_point(CRATE_LO, CRATE_HI, "bottom_center")
    lo = st.mesh.position.astype(np.float64).min(axis=0)
    hi = st.mesh.position.astype(np.float64).max(axis=0)
    assert np.allclose(G.anchor_point(lo, hi, "bottom_center"), gb, atol=1e-6)
    assert np.allclose(st.offset, gb - G.anchor_point(st.build.arrays["position"].min(axis=0),
                                                      st.build.arrays["position"].max(axis=0), "bottom_center"),
                       atol=1e-6)
    assert rep["align_to"]["anchor"] == "bottom_center"
    size = hi - lo
    assert rep["size_difference"] == pytest.approx(list(size - (CRATE_HI - CRATE_LO)), abs=1e-5)
    assert rep["max_abs_box_difference"] == pytest.approx(
        max(np.abs(lo - CRATE_LO).max(), np.abs(hi - CRATE_HI).max()), abs=1e-5)
    codes = [d.code for d in st.warnings]
    assert "W413" not in codes and "W415" not in codes and "W414" not in codes
    # the same crate without align_to sits off the capture: W415 with the offset to apply
    src = (ASSETS / "crate_ghost.asset").read_text().replace('align_to(ghost, anchor="bottom_center")', "")
    r = compile_asset(src, str(ASSETS / "crate_ghost_unaligned.asset"))
    st2 = PL.prepare(r, raster=False)
    w = [d for d in st2.warnings if d.code == "W415"]
    assert w and w[0].data["suggested_offset"] == pytest.approx(list(st.offset), abs=1e-5)
