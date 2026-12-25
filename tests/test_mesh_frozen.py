"""Frozen-mesh loader and validator (internals 6; patina/mesh/frozen.py)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from mesh_helpers import worker_sample
from patina.mesh import frozen
from patina.testing import mesh_samples


@pytest.fixture(scope="module")
def box():
    return mesh_samples.beveled_box_pair()


def _arrays(m):
    return {k: v.copy() for k, v in m.arrays().items()}


def _codes(err):
    return [d.code for d in err.value.diagnostics]


@pytest.mark.parametrize("name", list(mesh_samples.SAMPLES))
def test_samples_are_valid(name):
    m = mesh_samples.SAMPLES[name]()
    assert m.warnings == []
    assert m.position.dtype == np.float32 and m.triangles.dtype == np.uint32
    assert m.n_sharp > 0


def test_sample_counts(box):
    assert (box.n_vertices, box.n_triangles, box.n_sharp) == (192, 88, 96)
    assert box.parts == ["body", "lid"] and box.materials == ["paint", "steel"]
    assert set(box.tri_material[box.tri_part == 0].tolist()) == {0, 1}   # bottom face is steel


def test_save_load_round_trip(box, tmp_path):
    p = tmp_path / "m.npz"
    box.save(p)
    m2 = frozen.load(p)
    assert m2.content_hash() == box.content_hash()
    assert m2.header == box.header
    with np.load(p, allow_pickle=False) as z:           # header is a plain JSON string
        assert json.loads(str(z["header"]))["parts"] == ["body", "lid"]


def test_save_is_byte_deterministic(box, tmp_path):
    box.save(tmp_path / "a.npz")
    box.save(tmp_path / "b.npz")
    assert (tmp_path / "a.npz").read_bytes() == (tmp_path / "b.npz").read_bytes()


def test_worker_sample_loads():
    m = worker_sample()
    assert m.parts == ["body", "lid"] and m.n_triangles > 0
    assert m.header.get("frozen_mesh") == 1


def test_wider_dtypes_are_converted(box):
    a = _arrays(box)
    a["position"] = a["position"].astype(np.float64)
    a["triangles"] = a["triangles"].astype(np.int64)
    m = frozen.from_arrays(a, box.header)
    assert m.position.dtype == np.float32 and m.triangles.dtype == np.uint32


def test_missing_sharp_arrays_mean_none(box):
    a = {k: v for k, v in _arrays(box).items() if not k.startswith("sharp_")}
    m = frozen.from_arrays(a, {**box.header, "counts": {}})
    assert m.n_sharp == 0


BAD = {
    "missing": (lambda a, h: a.pop("normal"), "E430", "missing arrays ['normal']"),
    "shape": (lambda a, h: a.__setitem__("position", a["position"][:, :2]), "E430", "'position' has shape"),
    "rows": (lambda a, h: a.__setitem__("tri_part", a["tri_part"][:-1]), "E430", "'tri_part' has 87 rows"),
    "float_index": (lambda a, h: a.__setitem__("triangles", a["triangles"] + 0.5), "E430", "non-integer"),
    "string": (lambda a, h: a.__setitem__("normal", np.array([["x"] * 3] * len(a["normal"]))), "E430",
               "'normal' has dtype"),
    "index_range": (lambda a, h: a["triangles"].__setitem__((5, 1), 10_000), "E430", "index past"),
    "negative": (lambda a, h: a.__setitem__("tri_material", a["tri_material"].astype(np.int64) - 1),
                 "E430", "outside 0..2^32-1"),
    "nan": (lambda a, h: a["position"].__setitem__((3, 2), np.nan), "E430", "NaN or infinite"),
    "normal_len": (lambda a, h: a["normal"].__setitem__(7, a["normal"][7] * 2), "E430", "not unit length"),
    "repeat": (lambda a, h: a["triangles"].__setitem__((2, 2), a["triangles"][2, 0]), "E430", "repeat a vertex"),
    "part_id": (lambda a, h: a["tri_part"].__setitem__(0, 5), "E430", "'tri_part' has ids past the 2 names"),
    "units": (lambda a, h: h.__setitem__("units", "cm"), "E430", "header 'units'"),
    "up": (lambda a, h: h.__setitem__("up", "+Y"), "E430", "header 'up'"),
    "version": (lambda a, h: h.__setitem__("frozen_mesh", 2), "E430", "format version"),
    "counts": (lambda a, h: h.__setitem__("counts", {"V": 1, "T": 88, "E": 96}), "E430", "counts.V"),
    "sharp_partial": (lambda a, h: a.pop("sharp_normals"), "E430", "come as a set"),
    "convex_flag": (lambda a, h: a["sharp_convex"].__setitem__(0, 3), "E430", "'sharp_convex'"),
    "unknown": (lambda a, h: a.__setitem__("colour", np.zeros(3)), "E430", "unknown arrays"),
    "uv_alone": (lambda a, h: a.__setitem__("uv", np.zeros((len(a["position"]), 2), np.float32)), "E430",
                 "'uv' and 'xref'"),
}


@pytest.mark.parametrize("case", list(BAD))
def test_malformed_input_is_e430_naming_the_problem(box, case):
    change, code, text = BAD[case]
    a, h = _arrays(box), json.loads(json.dumps(box.header))
    change(a, h)
    with pytest.raises(frozen.FrozenMeshError) as e:
        frozen.from_arrays(a, h)
    assert code in _codes(e)
    msg = " | ".join(d.message for d in e.value.diagnostics)
    assert text in msg, msg


def test_flipped_winding_is_e431(box):
    a = _arrays(box)
    a["triangles"][[3, 10]] = a["triangles"][[3, 10]][:, ::-1]
    with pytest.raises(frozen.FrozenMeshError) as e:
        frozen.from_arrays(a, box.header)
    d = e.value.diagnostics[0]
    assert d.code == "E431" and d.data["triangles"] == [3, 10] and d.hint


def test_zero_area_triangle_is_a_warning(box):
    a = _arrays(box)
    # move one vertex onto its neighbour's position: triangle 0 collapses (others using it too)
    t = a["triangles"][0]
    a["position"][t[2]] = a["position"][t[1]]
    m = frozen.from_arrays(a, box.header)
    assert [w.code for w in m.warnings] == ["W430"]
    assert 0 in m.warnings[0].data["triangles"]


def test_several_problems_are_reported_together(box):
    a = _arrays(box)
    a["triangles"][5, 1] = 10_000
    a["normal"][7] *= 2
    with pytest.raises(frozen.FrozenMeshError) as e:
        frozen.from_arrays(a, box.header)
    assert len(e.value.diagnostics) == 2


def test_load_errors_are_diagnostics(tmp_path):
    with pytest.raises(frozen.FrozenMeshError) as e:
        frozen.load(tmp_path / "nope.npz")
    assert _codes(e) == ["E430"] and "no file" in str(e.value)
    p = tmp_path / "junk.npz"
    p.write_bytes(b"not a zip")
    with pytest.raises(frozen.FrozenMeshError) as e:
        frozen.load(p)
    assert "not a readable .npz" in str(e.value)
    p2 = tmp_path / "hdr.npz"
    np.savez(p2, header=np.array("{not json"))
    with pytest.raises(frozen.FrozenMeshError) as e:
        frozen.load(p2)
    assert "not JSON" in str(e.value)


def test_pickled_arrays_are_refused(tmp_path):
    p = tmp_path / "obj.npz"
    np.savez(p, position=np.array([object()] * 3, dtype=object))
    with pytest.raises(frozen.FrozenMeshError) as e:
        frozen.load(p)
    assert _codes(e) == ["E430"]
