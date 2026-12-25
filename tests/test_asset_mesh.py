"""The mesh side, built in Blender: part-method semantics as documented in
patina/lang/asset_ops.py and docs/mesh.md, .radial and .mirror(center=), boolean cutter materials
(W416) and faceted parts (W417). Skipped without the pinned Blender."""

from __future__ import annotations

import numpy as np
import pytest

from mesh_helpers import blender_or_skip, cache_dir  # noqa: F401
from patina.core.diagnostics import format_text
from patina.lang.asset import compile_asset
from patina.mesh.build import build_record
from patina.mesh.client import Worker
from patina.mesh.cli_mesh import facet_warnings


@pytest.fixture(scope="module")
def w(cache_dir):  # noqa: F811
    blender_or_skip()
    wk = Worker()
    wk.start()
    yield wk
    wk.close()


@pytest.fixture()
def work():
    """A scratch folder inside the repository, removed after the test."""
    import os
    import shutil

    from mesh_helpers import ROOT

    d = ROOT / "out" / f"pytest-b4-{os.getpid()}-{os.urandom(3).hex()}"
    d.mkdir(parents=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def build(w, text):
    r = compile_asset(text, "<asset>")
    assert r.mesh_ok, format_text(r.diagnostics)
    return r, build_record(r.build_record(), worker=w, use_cache=False)


def part_bounds(b):
    P, T, tp = b.arrays["position"], b.arrays["triangles"], b.arrays["tri_part"]
    out = {}
    for i, n in enumerate(b.parts):
        v = P[np.unique(T[tp == i])].astype(np.float64)
        out[n] = (np.round(v.min(0), 4), np.round(v.max(0), 4), int(np.sum(tp == i)))
    return out


SEM = '''
rx = cylinder(radius=0.05, height=1, segments=8).rotate(90, 0, 0)
ry = cylinder(radius=0.05, height=1, segments=8).rotate(0, 90, 0)
rz = box(size=(1, 0.1, 0.1), anchor="min_corner").rotate(0, 0, 90)
rxz = box(size=(0.1, 0.1, 1), anchor="min_corner").rotate(90, 0, 90)
order = box(size=(1, 0.1, 0.1), anchor="min_corner").at(5, 0, 0).rotate(0, 0, 90).scale(2, 1, 1)
mir = box(size=(0.1, 0.1, 0.1)).at(1, 1, 3).mirror("xy")
mirc = box(size=(0.1, 0.1, 0.1)).at(1, 0, 5).mirror("x", center=(2, 0, 0))
ext = extrude(rect(size=(0.2, 0.1), center=(2, 0)), depth=0.1).rotate(90, 0, 0)
boo = boolean(box(size=(0.4, 0.4, 0.4)).at(1, 0, 0), box(size=(0.1, 0.1, 1)).at(1, 0, 0)).at(0, 0, 7)
tor = lathe(circle(0.02, segments=12, center=(0.1, 0)), segments=24).at(0, 0, 9)
bolts = cylinder(radius=0.01, height=0.02, segments=6).at(0.2, 0, 11).radial(8)
bolts2 = cylinder(radius=0.01, height=0.02, segments=6).at(3.2, 0, 13).radial(4, center=(3, 0, 0))
arr = box(size=(0.1, 0.1, 0.1), anchor="min_corner").rotate(0, 0, 90).array(3, step=(0.5, 0, 0)).at(0, 0, 15)
prop = mesh(parts=[rx, ry, rz, rxz, order, mir, mirc, ext, boo, tor, bolts, bolts2, arr])
'''


def test_part_method_semantics(w):
    _, b = build(w, SEM)
    pb = part_bounds(b)

    def near(name, lo, hi):
        got = pb[name]
        assert np.allclose(got[0], lo, atol=1e-3) and np.allclose(got[1], hi, atol=1e-3), (name, got)

    near("rx", (-0.05, -1, -0.05), (0.05, 0, 0.05))           # rotate(90, 0, 0): +Z -> -Y
    near("ry", (0, -0.05, -0.05), (1, 0.05, 0.05))            # rotate(0, 90, 0): +Z -> +X
    near("rz", (-0.1, 0, 0), (0, 1, 0.1))                     # rotate(0, 0, 90): +X -> +Y
    near("rxz", (0, 0, 0), (1, 0.1, 0.1))                     # extrinsic X then Z: +Z -> -Y -> +X
    near("order", (4.9, 0, 0), (5, 2, 0.1))                   # scale, then rotate, then move
    near("mir", (-1.05, -1.05, 2.95), (1.05, 1.05, 3.05))
    assert pb["mir"][2] == 4 * 12                             # "xy": 4 boxes
    near("mirc", (0.95, -0.05, 4.95), (3.05, 0.05, 5.05))     # mirrored about x = 2
    assert pb["mirc"][2] == 2 * 12
    near("ext", (1.9, -0.1, -0.05), (2.1, 0, 0.05))           # extrude turns about the profile origin
    near("boo", (0.8, -0.2, 6.8), (1.2, 0.2, 7.2))            # boolean: no re-centring
    near("tor", (-0.12, -0.12, 8.98), (0.12, 0.12, 9.02))     # lathe of a circle: a torus
    near("bolts", (-0.21, -0.21, 11), (0.21, 0.21, 11.02))
    near("bolts2", (2.79, -0.21, 13), (3.21, 0.21, 13.02))
    assert pb["bolts"][2] == 8 * pb["bolts2"][2] // 4
    near("arr", (-0.1, 0, 15), (1.0, 0.1, 15.1))              # copies after the transform, world steps


def test_radial_copies_are_turned(w):
    _, b = build(w, 'k = box(size=(0.1, 0.02, 0.02)).at(0.3, 0, 0).radial(4)\nprop = mesh(parts=[k])\n')
    P = b.arrays["position"].astype(np.float64)
    # four arms along +X, +Y, -X, -Y: each arm's long side is radial
    for ax, sgn in ((0, 1), (1, 1), (0, -1), (1, -1)):
        far = P[np.argmax(sgn * P[:, ax])]
        assert abs(far[ax]) == pytest.approx(0.35, abs=1e-4) and abs(far[1 - ax]) <= 0.0101


def test_boolean_cutter_takes_the_target_material(w):
    r, b = build(w, 'a = box(size=(0.4, 0.4, 0.4), material="concrete")\n'
                    'c = box(size=(0.1, 0.1, 1))\nh = boolean(a, c)\nprop = mesh(parts=[h])\n')
    assert b.materials == ["concrete"]
    assert "W416" not in [d.code for d in r.diagnostics]


def test_faceted_tube_warns_and_fine_tube_does_not(w):
    _, b = build(w, 'tube = sweep(circle(0.012, segments=12), path=[(0, 0, 0), (0, 0, 0.2), (0.2, 0, 0.2)], '
                    'fillet=0.04)\n'
                    'fine = sweep(circle(0.012, segments=24), path=[(0, 0.1, 0), (0, 0.1, 0.2), (0.2, 0.1, 0.2)], '
                    'fillet=0.04)\n'
                    'nut = cylinder(radius=0.02, height=0.02, segments=6).at(0, 0.3, 0)\n'
                    'rib = box(size=(0.3, 0.02, 0.2), bevel=0.003, segments=4).at(0, 0.6, 0)\n'
                    'prop = mesh(parts=[tube, fine, nut, rib])\n')
    ws = facet_warnings(b, "t.asset")
    assert [d.data["part"] for d in ws] == ["tube"], format_text(ws)
    assert ws[0].code == "W417" and ws[0].data["facet_angle"] == pytest.approx(30, abs=1)
    assert "24" in ws[0].hint and "edge_angle=" in ws[0].hint
    # a larger edge_angle makes the facets smooth: no warning
    _, b2 = build(w, 'tube = sweep(circle(0.012, segments=12), path=[(0, 0, 0), (0, 0, 0.2)])\n'
                     'prop = mesh(parts=[tube], edge_angle=35)\n')
    assert facet_warnings(b2, "t.asset") == []


# ------------------------------------------------------------------ 3: texture budget at the default size

MAT_BOX = ('body = box(size=(0.6, 0.3, 0.2), anchor="bottom_center", bevel=0.004, material="paint")\n'
           'prop = mesh(parts=[body], uv=atlas(resolution=2048))\n'
           'g = fbm3d(prop.position, scale=6, seed=1)\n'
           'material(base=surface(albedo=mix("#303030", "#909090", g), roughness=g.levels(0.3, 0.7)))\n')


def test_default_size_falls_back_when_the_budget_is_too_small(w, work, monkeypatch):
    from patina.core.evaluator import EvaluationError
    from patina.tex import atlas as TA
    from patina.tex.atlas_cli import asset_material_state, material_lines

    f = work / "b.asset"
    f.write_text(MAT_BOX)
    real = TA.evaluate_asset

    def small_budget(state, *a, **k):
        if state.size > 1024:
            raise EvaluationError([{"code": "E505", "severity": "error", "message": "texture pool budget exceeded"}])
        return real(state, *a, **k)

    monkeypatch.setattr(TA, "evaluate_asset", small_budget)
    st, res, warns = asset_material_state(str(f), None, worker=w)
    assert st.size == 1024
    assert [d.code for d in warns if d.code == "W418"] == ["W418"]
    assert any(line.startswith("memory: texture peak") for line in material_lines(st, res, None))


def test_fits_up_to():
    from patina.tex.atlas import fits_up_to

    budget = lambda s: 2 << 30 if s <= 2048 else 4 << 30  # noqa: E731
    assert fits_up_to(900 << 20, 2048, budget) == 4096
    assert fits_up_to(1500 << 20, 2048, budget) == 2048
    assert fits_up_to(1500 << 20, 1024, budget) == 1024


# ------------------------------------------------------------------ 4: stats on an asset (numbers, no image)


def test_mcp_stats_on_asset_text_and_cli(w, work, monkeypatch, capsys):
    import json

    from patina import cli, mcp_assets, mcp_server

    monkeypatch.setenv("PATINA_MCP_OUT", str(work / "mcp"))
    monkeypatch.setattr(mcp_assets, "worker", lambda: w)
    text = MAT_BOX.replace("resolution=2048", "resolution=512") + ""
    text = text.replace("material(base=", 'material(layers=[layer("dark", surface(albedo="#101010"), '
                                          'mask=g.threshold(0.55))], base=')
    def asset_json(t):
        assert not t.startswith("{")                 # the readable text comes first
        return json.loads(t[t.index("\n\n{") + 2:])

    rep = asset_json(mcp_server.tool_stats(text, size=256))
    names = [it["name"] for it in rep["items"]]
    assert names == ["albedo", "roughness", "metallic", "height"]
    assert rep["layers"][0]["name"] == "dark" and 0 < rep["layers"][0]["coverage"] < 100
    assert "visible" in rep["layers"][0] and rep["seams"]["ratio"]
    assert next(it for it in rep["items"] if it["name"] == "height")["unit"] == "mm"
    assert "no image written" in rep["text"] and not list((work / "mcp").glob("renders/*"))
    rep = asset_json(mcp_server.tool_stats(text, targets=["g", "layer:dark.mask"], size=256))
    assert [it["name"] for it in rep["items"]] == ["g", "layer:dark.mask"]
    f = work / "b.asset"
    f.write_text(text)
    assert cli.main(["stats", str(f), "--size", "256"]) == 0
    assert "layers (share of the mesh's texels" in capsys.readouterr().out


def test_looks_like_asset():
    from patina.mcp_assets import looks_like_asset

    assert looks_like_asset("x/prop.asset") and looks_like_asset(MAT_BOX)
    assert not looks_like_asset("g = fbm(freq=4)\nmaterial(base=surface(albedo=\"#808080\"))\n")
    assert not looks_like_asset("presets/x.pat")


def test_asset_sheet_focus(w, work, monkeypatch):
    import json

    from patina import mcp_assets
    from patina.mcp_server import ToolError

    monkeypatch.setenv("PATINA_MCP_OUT", str(work / "mcp"))
    monkeypatch.setattr(mcp_assets, "worker", lambda: w)
    text = ('body = box(size=(0.6, 0.3, 0.2), anchor="bottom_center")\n'
            'lid = box(size=(0.62, 0.32, 0.03)).at(0, 0, 0.215)\nprop = mesh(parts=[body, lid])\n')
    out = mcp_assets.tool_asset_sheet(text, mode="clay", focus="lid", width=768)
    head = out[0].text
    assert head.startswith("close-up of the part 'lid'")
    info = json.loads(head[head.index("{"):])
    assert ".focus.sheet.png" in info["image"]["path"]
    out = mcp_assets.tool_asset_sheet(text, mode="clay", focus=[-0.1, -0.2, 0.0, 0.1, 0.2, 0.1], width=768)
    assert "cut open" in out[0].text
    with pytest.raises(ToolError) as e:
        mcp_assets.tool_asset_sheet(text, mode="clay", focus="lidd", width=768)
    assert "E401" in str([d.code for d in e.value.diagnostics]) and "lid" in e.value.diagnostics[0].hint
