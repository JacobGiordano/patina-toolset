"""Mesh ops in the real Blender worker: every primitive and combiner, transforms, ids, sharp edges,
the crate/barrel determinism goldens, and the `patina mesh` / `patina check` commands."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from mesh_helpers import ASSETS, blender_or_skip, cache_dir, geometry_checks  # noqa: F401
from patina.lang.asset import compile_asset_file
from patina.mesh.build import FROZEN_ARRAYS, build_record, load_npz
from patina.mesh.client import Worker, WorkerError

GOLDENS = Path(__file__).resolve().parent / "data" / "mesh_goldens.json"


@pytest.fixture(scope="module")
def w(cache_dir):  # noqa: F811
    blender_or_skip()
    wk = Worker()
    wk.start()
    yield wk
    wk.close()


def build(w, *shapes, edge_angle=20.0, names=None):
    parts = [{"name": (names or [f"p{i}" for i in range(len(shapes))])[i], "shape": s} for i, s in enumerate(shapes)]
    return build_record({"edge_angle": edge_angle, "parts": parts}, worker=w, use_cache=False)


def box(size=(1, 1, 1), material=None, **kw):
    r = {"op": "box", "args": dict({"size": list(size)}, **kw)}
    if material:
        r["material"] = material
    return r


def closed(points):
    return {"points": [list(p) for p in points], "closed": True}


def circle(r, n=16, c=(0.0, 0.0)):
    return closed([(c[0] + r * math.cos(2 * math.pi * k / n), c[1] + r * math.sin(2 * math.pi * k / n))
                   for k in range(n)])


# --------------------------------------------------------------------------- primitives


@pytest.mark.parametrize("anchor,zlo", [("center", -0.5), ("bottom_center", 0.0), ("top_center", -1.0),
                                        ("min_corner", 0.0)])
def test_box_anchor(w, anchor, zlo):
    b = build(w, box((2, 1, 1), anchor=anchor))
    s = geometry_checks(b)
    assert s["bounds"]["size"] == [2.0, 1.0, 1.0]
    assert s["bounds"]["min"][2] == zlo
    assert abs(s["volume_m3"] - 2.0) < 1e-6 and s["triangles"] == 12
    assert s["sharp_edges"]["total"] == 12 and s["sharp_edges"]["convex"] == 12


def test_box_bevel(w):
    b = build(w, box((0.6, 0.3, 0.21), bevel=0.004, segments=2))
    s = geometry_checks(b)
    assert np.allclose(s["bounds"]["size"], [0.6, 0.3, 0.21], atol=1e-6)
    assert 0.99 * 0.6 * 0.3 * 0.21 < s["volume_m3"] < 0.6 * 0.3 * 0.21
    assert s["sharp_edges"]["groups"] == 12          # one group per bevel strip
    # the bevelled strip is smooth inside: more corner normals than flat faces would give
    assert s["vertices"] > 24


def test_box_bad_bevel(w):
    with pytest.raises(WorkerError) as e:
        build(w, box((0.1, 0.1, 0.1), bevel=0.06))
    assert e.value.code == "E_ARG" and e.value.where == "p0"


def test_cylinder(w):
    b = build(w, {"op": "cylinder", "args": {"radius": 0.2, "height": 0.5, "segments": 32}})
    s = geometry_checks(b)
    assert s["bounds"]["min"][2] == 0.0 and abs(s["bounds"]["max"][2] - 0.5) < 1e-7
    area = 0.5 * 32 * 0.2 ** 2 * math.sin(2 * math.pi / 32)
    assert abs(s["volume_m3"] - area * 0.5) < 1e-6
    assert s["sharp_edges"]["total"] == 64 and s["sharp_edges"]["groups"] == 2   # two rims
    # sides are smooth (11.25 degrees between segments): side vertices carry radial normals
    n = b.arrays["normal"]
    assert np.sum(np.abs(n[:, 2]) < 1e-6) >= 64


def test_cylinder_bevel(w):
    b = build(w, {"op": "cylinder", "args": {"radius": 0.2, "height": 0.5, "bevel": 0.01}})
    s = geometry_checks(b)
    assert s["sharp_edges"]["groups"] == 2 and s["triangles"] > 124


def test_sphere(w):
    b = build(w, {"op": "sphere", "args": {"radius": 0.3, "segments": 32, "rings": 16}})
    s = geometry_checks(b)
    assert s["sharp_edges"]["total"] == 0 and abs(s["volume_m3"] - 4 / 3 * math.pi * 0.027) < 0.004
    assert s["triangles"] == 32 * 2 + 32 * 14 * 2


def test_plane_is_open(w):
    b = build(w, {"op": "plane", "args": {"size": [1, 2]}})
    s = geometry_checks(b, closed=False)
    assert not s["manifold"] and s["boundary_edges"] == 4 and s["triangles"] == 2
    assert np.allclose(b.arrays["normal"], [0, 0, 1])


def test_lathe_open_profile_closes_at_axis(w):
    prof = {"points": [[0, 0], [0.27, 0], [0.30, 0.3], [0.27, 0.6], [0, 0.6]], "closed": False}
    b = build(w, {"op": "lathe", "args": {"profile": prof, "segments": 24}})
    s = geometry_checks(b)
    assert np.allclose(s["bounds"]["size"], [0.6, 0.6, 0.6], atol=2e-3)
    # the reversed profile gives the same mesh orientation (outward)
    prof2 = dict(prof, points=prof["points"][::-1])
    s2 = geometry_checks(build(w, {"op": "lathe", "args": {"profile": prof2, "segments": 24}}))
    assert abs(s2["volume_m3"] - s["volume_m3"]) < 1e-9


def test_lathe_closed_profile_is_a_ring(w):
    prof = closed([(0.3, 0), (0.31, 0), (0.31, 0.03), (0.3, 0.03)])
    s = geometry_checks(build(w, {"op": "lathe", "args": {"profile": prof, "segments": 48}}))
    exact = math.pi * (0.31 ** 2 - 0.3 ** 2) * 0.03
    assert abs(s["volume_m3"] - exact) / exact < 0.01
    assert s["sharp_edges"]["groups"] == 4


def test_lathe_partial_angle_is_open(w):
    prof = closed([(0.3, 0), (0.31, 0), (0.31, 0.03), (0.3, 0.03)])
    s = geometry_checks(build(w, {"op": "lathe", "args": {"profile": prof, "angle": 90.0, "segments": 8}}),
                        closed=False)
    assert not s["manifold"] and s["bounds"]["min"][0] >= -1e-9 and s["bounds"]["min"][1] >= -1e-9


def test_extrude_concave_polygon(w):
    prof = closed([(0, 0), (0.1, 0), (0.1, 0.05), (0.05, 0.02), (0, 0.05)])
    b = build(w, {"op": "extrude", "args": {"profile": prof, "depth": 0.02}})
    s = geometry_checks(b)
    area = 0.1 * 0.05 - 0.5 * 0.1 * 0.03
    assert abs(s["volume_m3"] - area * 0.02) < 1e-9
    assert s["sharp_edges"]["concave"] == 1           # the notch


def test_extrude_clockwise_profile_is_fixed(w):
    prof = closed([(0, 0), (0, 1), (1, 1), (1, 0)])
    s = geometry_checks(build(w, {"op": "extrude", "args": {"profile": prof, "depth": 1.0}}))
    assert abs(s["volume_m3"] - 1.0) < 1e-6


def test_sweep_with_fillet(w):
    path = [[0, 0, 0], [0, 0.03, 0], [0.12, 0.03, 0], [0.12, 0, 0]]
    sh = {"op": "sweep", "args": {"profile": circle(0.005, 24), "path": path, "fillet": 0.01,
                                  "fillet_segments": 6}}
    s = geometry_checks(build(w, sh))
    assert np.allclose(s["bounds"]["size"], [0.13, 0.035, 0.01], atol=1.5e-3)
    assert s["sharp_edges"]["total"] == 48 and s["sharp_edges"]["concave"] == 0     # only the two end rims
    mitre = geometry_checks(build(w, dict(sh, args=dict(sh["args"], fillet=0.0))))
    assert mitre["sharp_edges"]["total"] > 48 and mitre["sharp_edges"]["concave"] > 0


def test_sweep_bad_path(w):
    with pytest.raises(WorkerError) as e:
        build(w, {"op": "sweep", "args": {"profile": circle(0.01), "path": [[0, 0, 0], [0, 0, 0]]}})
    assert e.value.code == "E_ARG"


# --------------------------------------------------------------------------- combiners


def test_bevel_op(w):
    s0 = geometry_checks(build(w, box()))
    s = geometry_checks(build(w, {"op": "bevel", "args": {"width": 0.05, "segments": 3}, "inputs": [box()]}))
    assert s["triangles"] > s0["triangles"] and s["volume_m3"] < 1.0
    # with 3 segments the outer rails turn by 15 degrees (not sharp); the inner rails run on through the
    # corner patches, so the strips may share groups
    assert 1 <= s["sharp_edges"]["groups"] <= 12


def test_subdivide(w):
    sh = {"op": "subdivide", "args": {"levels": 2, "smooth": True}, "inputs": [box()]}
    s = geometry_checks(build(w, sh))
    assert s["triangles"] == 6 * 16 * 2 and s["volume_m3"] < 1.0
    flat = geometry_checks(build(w, dict(sh, args={"levels": 1, "smooth": False})))
    assert flat["triangles"] == 6 * 4 * 2 and abs(flat["volume_m3"] - 1.0) < 1e-6


@pytest.mark.parametrize("operation,vol", [("difference", 1 - 0.125), ("union", 1 + 0.125 * 3 / 2 - 0.125 / 2 * 0),
                                           ("intersect", 0.125)])
def test_boolean(w, operation, vol):
    cutter = box((0.5, 0.5, 0.5), material="steel")
    cutter["xf"] = {"at": [0.5, 0.5, 0.5]}
    sh = {"op": "boolean", "args": {"operation": operation}, "inputs": [box(material="paint"), cutter]}
    b = build(w, sh)
    s = geometry_checks(b)
    expect = {"difference": 1 - 0.25 ** 3, "union": 1 + 0.5 ** 3 - 0.25 ** 3, "intersect": 0.25 ** 3}[operation]
    assert abs(s["volume_m3"] - expect) < 1e-6, (operation, s["volume_m3"])
    # material ids survive the boolean: cut faces carry the cutter's material
    assert b.materials == ["paint", "steel"]
    assert s["materials"]["steel"] > 0 and s["materials"]["paint"] > 0


def test_boolean_empty(w):
    far = box((0.1, 0.1, 0.1))
    far["xf"] = {"at": [5, 0, 0]}
    with pytest.raises(WorkerError) as e:
        build(w, {"op": "boolean", "args": {"operation": "intersect"}, "inputs": [box(), far]})
    assert e.value.code == "E_GEOMETRY" and "boolean" in e.value.message


# --------------------------------------------------------------------------- transforms and ids


def test_trs_about_anchor(w):
    sh = box((0.2, 0.1, 0.05), anchor="bottom_center")
    sh["xf"] = {"at": [1, 2, 3], "rotate": [0, 0, 90], "scale": [2, 1, 1]}
    s = geometry_checks(build(w, sh))
    # scale x2 along local X, then rotate 90 about Z (local X -> world Y), then translate
    assert np.allclose(s["bounds"]["min"], [0.95, 1.8, 3.0], atol=1e-6)
    assert np.allclose(s["bounds"]["max"], [1.05, 2.2, 3.05], atol=1e-6)


def test_rotation_is_exact_for_right_angles(w):
    sh = box((0.2, 0.1, 0.05))
    sh["xf"] = {"rotate": [90, 0, 0]}
    p = build(w, sh).arrays["position"]
    assert set(np.abs(p).ravel().tolist()) <= {float(np.float32(x)) for x in (0.1, 0.05, 0.025)}


def test_negative_scale_keeps_outward_winding(w):
    sh = box()
    sh["xf"] = {"scale": [-1, 1, 1]}
    geometry_checks(build(w, sh))


def test_array_then_mirror_in_call_order(w):
    sh = box((0.02, 0.004, 0.1))
    sh["xf"] = {"at": [-0.18, -0.152, 0.0]}
    sh["post"] = [{"op": "array", "count": 4, "step": [0.12, 0, 0]}, {"op": "mirror", "axes": "y"}]
    s = geometry_checks(build(w, sh))
    assert s["triangles"] == 12 * 8
    assert np.allclose(s["bounds"]["min"], [-0.19, -0.154, -0.05], atol=1e-6)
    assert np.allclose(s["bounds"]["max"], [0.19, 0.154, 0.05], atol=1e-6)


@pytest.mark.parametrize("post", [[{"op": "mirror", "axes": "x"}],
                                  [{"op": "array", "count": 3, "step": [0.1, 0, 0]}, {"op": "mirror", "axes": "y"}]])
def test_copies_of_a_bevelled_box_are_exact(w, post):
    """Bevel frees elements, and from_mesh refills those slots first; the copy used to
    move a mix of old and new vertices (scrambled slivers, concave 'sharp' edges, 5x the area)."""
    one = geometry_checks(build(w, box((0.03, 0.008, 0.012), bevel=0.002, segments=1)))
    sh = box((0.03, 0.008, 0.012), bevel=0.002, segments=1)
    sh["xf"] = {"at": [-0.17, -0.17, 0.2]}
    sh["post"] = post
    s = geometry_checks(build(w, sh))
    n = 2 if len(post) == 1 else 6
    assert s["triangles"] == n * one["triangles"]
    assert abs(s["volume_m3"] - n * one["volume_m3"]) < 1e-3 * n * one["volume_m3"]
    assert s["sharp_edges"]["concave"] == 0 and s["sharp_edges"]["convex"] == n * one["sharp_edges"]["convex"]


def test_mirror_two_axes(w):
    sh = box((0.1, 0.1, 0.1), anchor="min_corner")
    sh["xf"] = {"at": [0.1, 0.1, 0]}
    sh["post"] = [{"op": "mirror", "axes": "xy"}]
    s = geometry_checks(build(w, sh))
    assert s["triangles"] == 48 and np.allclose(s["bounds"]["min"], [-0.2, -0.2, 0])


def test_part_and_material_ids(w):
    a = box(material="paint")
    b = box((0.5, 0.5, 0.5), material="steel")
    b["xf"] = {"at": [2, 0, 0]}
    c = box((0.5, 0.5, 0.5), material="paint")
    c["xf"] = {"at": [4, 0, 0]}
    m = build(w, a, b, c, names=["body", "latch", "lid"])
    assert m.parts == ["body", "latch", "lid"] and m.materials == ["paint", "steel"]
    tp, tm = m.arrays["tri_part"], m.arrays["tri_material"]
    assert list(np.bincount(tp)) == [12, 12, 12]
    assert list(tm[tp == 0]) == [0] * 12 and list(tm[tp == 1]) == [1] * 12 and list(tm[tp == 2]) == [0] * 12
    sp = m.arrays["sharp_part"]
    assert list(np.bincount(sp)) == [12, 12, 12]


def test_sharp_edge_records(w):
    m = build(w, box())
    a = m.arrays
    seg = a["sharp_segments"]
    assert seg.shape == (12, 6) and np.allclose(np.linalg.norm(seg[:, :3] - seg[:, 3:], axis=1), 1.0)
    n1, n2 = a["sharp_normals"][:, :3], a["sharp_normals"][:, 3:]
    assert np.allclose(np.einsum("ij,ij->i", n1, n2), 0, atol=1e-6)
    assert np.all(a["sharp_convex"] == 1)


def test_edge_angle_controls_sharpness(w):
    sh = {"op": "cylinder", "args": {"radius": 0.2, "height": 0.5, "segments": 12}}    # 30 degrees apart
    assert build(w, sh, edge_angle=20.0).summary()["sharp_edges"]["total"] == 24 + 12
    assert build(w, sh, edge_angle=40.0).summary()["sharp_edges"]["total"] == 24


# --------------------------------------------------------------------------- goldens


def _golden_entry(build_) -> dict:
    return {"hashes": build_.array_hashes(), "summary": build_.summary()}


@pytest.mark.parametrize("name", ["ammo_crate", "barrel"])
def test_determinism_goldens(w, name):
    """Crate and barrel build bit-identically: twice in one worker, again in a fresh worker, and against
    the committed goldens (PATINA_UPDATE_GOLDENS=1 rewrites them)."""
    r = compile_asset_file(ASSETS / f"{name}.asset")
    assert r.mesh_ok, r.diagnostics
    rec = r.build_record()
    b1 = build_record(rec, worker=w, use_cache=False)
    b2 = build_record(rec, worker=w, use_cache=False)
    with Worker() as fresh:
        b3 = build_record(rec, worker=fresh, use_cache=False)
    for k in FROZEN_ARRAYS:
        assert b1.arrays[k].tobytes() == b2.arrays[k].tobytes() == b3.arrays[k].tobytes(), k
    entry = _golden_entry(b1)
    geometry_checks(b1)
    if os.environ.get("PATINA_UPDATE_GOLDENS") == "1":
        data = json.loads(GOLDENS.read_text()) if GOLDENS.exists() else {}
        data[name] = dict(entry, mesh_hash=r.mesh_hash)
        GOLDENS.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        pytest.skip("goldens rewritten")
    gold = json.loads(GOLDENS.read_text())[name]
    assert r.mesh_hash == gold["mesh_hash"], "the recipe compiles to a different mesh record"
    assert entry["summary"] == gold["summary"]
    assert entry["hashes"] == gold["hashes"]


def test_cache_round_trip(w, cache_dir):  # noqa: F811
    r = compile_asset_file(ASSETS / "sample_box2.asset")
    b1 = build_record(r.build_record(), worker=w)
    b2 = build_record(r.build_record(), worker=w)
    assert not b1.cached and b2.cached and b1.key == b2.key
    for k in FROZEN_ARRAYS:
        assert np.array_equal(b1.arrays[k], b2.arrays[k])
    assert b2.header == b1.header
    assert list((cache_dir / "v1" / "mesh").rglob("mesh.npz"))


def test_sample_frozen_mesh_matches_recipe(w):
    """tests/data/frozen_sample_box2.npz is what the recipe builds today."""
    r = compile_asset_file(ASSETS / "sample_box2.asset")
    b = build_record(r.build_record(), worker=w, use_cache=False)
    s = load_npz(Path(__file__).resolve().parent / "data" / "frozen_sample_box2.npz")
    for k in FROZEN_ARRAYS:
        assert np.array_equal(b.arrays[k], s.arrays[k]), k
    assert s.header["parts"] == ["body", "lid"] and s.header["materials"] == ["paint", "steel"]


# --------------------------------------------------------------------------- CLI


def test_cli_mesh_json(w, capsys):
    from patina.cli import main

    out = Path(os.environ["PATINA_CACHE_DIR"]) / "barrel.npz"
    assert main(["mesh", str(ASSETS / "barrel.asset"), "--json", "-o", str(out)]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] and doc["summary"]["manifold"] and doc["npz"] == str(out)
    assert list(doc["summary"]["parts"]) == ["staves", "band_low", "band_mid1", "band_mid2", "band_top"]
    assert load_npz(out).header["counts"]["T"] == doc["summary"]["triangles"]


def test_cli_mesh_text_crate_builds_despite_texture_part(w, capsys):
    from patina.cli import main

    assert main(["mesh", str(ASSETS / "ammo_crate.asset")]) == 0
    out = capsys.readouterr().out
    for word in ("triangles", "parts      body", "materials  paint", "bounds", "sharp", "manifold   yes"):
        assert word in out, word


def test_cli_mesh_worker_error_is_a_diagnostic(w, capsys, tmp_path_factory):
    from patina.cli import main

    rec = Path(os.environ["PATINA_CACHE_DIR"]) / "bad.asset"
    rec.write_text('a = box(size=(1, 1, 1))\nb = box(size=(0.1, 0.1, 0.1)).at(5, 0, 0)\n'
                   'x = boolean(a, b, operation="intersect")\nprop = mesh(parts=[x])\n')
    assert main(["mesh", str(rec), "--no-cache"]) == 1
    err = capsys.readouterr().err
    assert "E402" in err and "bad.asset:4:" in err
