"""Asset files and the MCP server: file-system errors named
(not E506), unknown MCP arguments rejected, the asset A/B sheet, focus framing and cut caps, asset stats
restriction and layout, the memory estimate, sub-texel notes, used material slots, per-copy ids and the
angle/radius maps. Tests that build meshes need the pinned Blender (skipped without it)."""

from __future__ import annotations

import errno
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from mesh_helpers import blender_or_skip, cache_dir  # noqa: F401
from patina.core.diagnostics import fs_error_diagnostic

REPO = Path(__file__).resolve().parent.parent

SMALL = '''
body = box(size=(0.4, 0.3, 0.2), anchor="bottom_center", bevel=0.004, material="paint")
cap  = cylinder(radius=0.05, height=0.03, segments=16, material="steel").at(0, 0, 0.2)
prop = mesh(parts=[body, cap], uv=atlas(resolution=256, padding=4), bake=["ao", "edge_convex"])
grime = fbm3d(prop.position, scale=4, octaves=4, seed=2)
paint = surface(albedo=mix("#3c4a2e", "#55603f", grime), roughness=0.6, metallic=0.0)
steel = surface(albedo="#9a9a96", roughness=0.35, metallic=1.0)
edge  = prop.edge_convex.levels(0.0, 0.008).invert()
material(base=paint, layers=[
    layer("steel_parts", steel, mask=prop.material_mask("steel")),
    layer("wear", steel, mask=(edge * 0.8 + grime.levels(0.3, 0.7) * 0.3).smoothstep(0.6, 0.66),
          height=subtract(depth=0.0002)),
])
'''


@pytest.fixture()
def work():
    """A scratch folder inside the repository, removed after the test."""
    d = REPO / "out" / f"pytest-polish-{os.getpid()}-{os.urandom(3).hex()}"
    d.mkdir(parents=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture()
def w(cache_dir, monkeypatch):  # noqa: F811
    from patina import mcp_assets
    from patina.mesh.client import Worker

    blender_or_skip()
    wk = Worker()
    wk.start()
    monkeypatch.setattr(mcp_assets, "worker", lambda: wk)
    yield wk
    wk.close()


@pytest.fixture()
def mcp_out(work, monkeypatch):
    monkeypatch.setenv("PATINA_MCP_OUT", str(work / "mcp"))
    monkeypatch.setenv("PATINA_DEVICE", "cpu")
    return work / "mcp"


def head_json(text: str) -> dict:
    return json.loads(text[text.rindex("\n\n{") + 2:])


# ------------------------------------------------------------------ 1: file-system errors are not "a bug"


def test_fs_error_names_folder_and_cause(work, monkeypatch):
    monkeypatch.setenv("PATINA_CACHE_DIR", str(work / "cache"))
    e = OSError(errno.EROFS, "Read-only file system", str(work / "cache" / "v1" / "logs" / "worker-1.log"))
    d = fs_error_diagnostic(e)
    assert d.code == "E601" and "worker-1.log" in d.message and "Read-only" in d.message
    assert "read-only" in d.hint and "patina cache folder" in d.hint and "PATINA_CACHE_DIR" in d.hint
    d = fs_error_diagnostic(PermissionError(errno.EACCES, "Permission denied", str(work / "x.png")))
    assert d.code == "E601" and "no permission" in d.hint
    assert fs_error_diagnostic(OSError(errno.EIO, "I/O error")) is None
    assert fs_error_diagnostic(ValueError("x")) is None


def test_mcp_safe_maps_read_only_to_e601(work, monkeypatch):
    from patina import mcp_server as M

    monkeypatch.setenv("PATINA_MCP_OUT", str(work / "mcp"))

    def body():
        raise OSError(errno.EROFS, "Read-only file system", str(work / "mcp" / "renders" / "a.png"))

    doc = json.loads(M.safe(body)())
    d = doc["diagnostics"][0]
    assert d["code"] == "E601" and "bug" not in d["hint"] and "MCP output folder" in d["hint"]

    def bug():
        raise KeyError("x")

    assert json.loads(M.safe(bug)())["diagnostics"][0]["code"] == "E506"


def test_worker_start_in_read_only_cache_is_e601(work, monkeypatch):
    """The eval's case: the Blender worker's log/jobs folder under a read-only cache."""
    from patina import mcp_server as M
    from patina.mesh.client import Worker

    blender_or_skip()
    ro = work / "ro_cache"
    ro.mkdir()
    ro.chmod(0o555)
    try:
        if os.access(ro, os.W_OK):
            pytest.skip("running as a user who can write anywhere")
        monkeypatch.setenv("PATINA_CACHE_DIR", str(ro))

        def start():
            Worker().start()

        doc = json.loads(M.safe(start)())
        d = doc["diagnostics"][0]
        assert d["code"] == "E601", d
        assert str(ro) in d["message"] and "PATINA_CACHE_DIR" in d["hint"]
    finally:
        ro.chmod(0o755)


def test_cli_maps_read_only_to_e601(work, capsys, monkeypatch):
    from patina import cli

    def boom(a):
        raise OSError(errno.EROFS, "Read-only file system", str(work / "o.png"))

    monkeypatch.setattr(cli, "build_parser", lambda: _Parser(boom))
    assert cli.main([]) == cli.EXIT_RECIPE
    err = capsys.readouterr().err
    assert "E601" in err and "internal error" not in err


class _Parser:
    def __init__(self, fn):
        self.fn = fn

    def parse_args(self, argv):
        import argparse

        return argparse.Namespace(fn=self.fn, json=False)

    def parse_known_args(self, argv):
        return self.parse_args(argv), []


# ------------------------------------------------------------------ 2: unknown MCP arguments, asset A/B


def _call(tool: str, **args):
    pytest.importorskip("mcp")
    import anyio
    from mcp.shared.memory import create_connected_server_and_client_session

    from patina import mcp_server as M

    async def go():
        async with create_connected_server_and_client_session(M.build_server()._mcp_server) as s:
            return await s.call_tool(tool, args)

    return anyio.run(go)


def test_unknown_argument_is_e202(mcp_out):
    res = _call("list_ops", gruop="part")
    doc = json.loads(res.content[0].text)
    assert doc["ok"] is False and doc["diagnostics"][0]["code"] == "E202"
    assert "did you mean 'group'" in doc["diagnostics"][0]["hint"]
    res = _call("render", recipe="x", againts="y")
    d = json.loads(res.content[0].text)["diagnostics"][0]
    assert d["code"] == "E202" and "against" in d["hint"]
    # known arguments still work
    assert "box(" in _call("list_ops", group="part").content[0].text


def test_asset_sheet_against_refuses_images_and_all(mcp_out):
    from patina import mcp_assets
    from patina.mcp_server import ToolError

    with pytest.raises(ToolError) as e:
        mcp_assets.tool_asset_sheet(SMALL, mode="material", against="/x/old.png")
    assert e.value.diagnostics[0].code == "E213" and "not an image" in e.value.diagnostics[0].message
    with pytest.raises(ToolError) as e:
        mcp_assets.tool_asset_sheet(SMALL, mode="all", against=SMALL)
    assert e.value.diagnostics[0].code == "E213"


def test_asset_sheet_against(w, mcp_out):
    from PIL import Image

    from patina import mcp_assets

    new = SMALL.replace("#3c4a2e", "#6a2e2e")
    out = mcp_assets.tool_asset_sheet(new, mode="material", size=256, width=768, against=SMALL)
    text = out[0].text
    assert text.startswith("A/B: columns A")
    info = head_json(text)
    assert info["image"]["path"].endswith(".ab.sheet.png") and info["against_path"]
    views = info["report"]["ab_views"]
    assert set(views) == {"three_quarter_front", "front", "right", "three_quarter_back"}
    assert all(v["changed"] > 0.05 for v in views.values())
    img = Image.open(info["image"]["path"])
    assert img.width == 768 and img.height > 4 * 256
    # the same recipe on both sides: nothing changed
    out = mcp_assets.tool_asset_sheet(SMALL, mode="clay", size=256, width=768, against=SMALL)
    views = head_json(out[0].text)["report"]["ab_views"]
    assert all(v["changed"] == 0 for v in views.values())


# ------------------------------------------------------------------ 5: focus framing, caps, copies


def test_perspective_fit_box_fills_the_panel():
    from patina.preview.mesh3d import camera

    c = np.zeros(3)
    for half in (np.array([0.02, 0.02, 0.45]), np.array([0.3, 0.25, 0.02]), np.array([0.4, 0.02, 0.02])):
        r = float(np.linalg.norm(half))
        loose = camera("three_quarter_front", c, r, half)
        tight = camera("three_quarter_front", c, r, half, fit_box=True)
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half

        def extent(cam):
            p = cam.project(corners, 1000)
            return (p.max(0) - p.min(0)).max()

        assert 800 < extent(tight) < 975, (half, extent(tight))     # the box's corners fill the panel
        assert extent(tight) >= extent(loose) * 0.97


def test_focus_box_frames_geometry_and_caps(w, mcp_out):
    from PIL import Image

    from patina import mcp_assets

    text = ('leg = box(size=(0.04, 0.04, 0.9), anchor="bottom_center")\n'
            'slats = box(size=(0.5, 0.06, 0.02)).at(0, 0, 0.5).array(3, step=(0, 0.08, 0))\n'
            'prop = mesh(parts=[leg, slats])\n')
    # a generous box around the leg's lower half: the frame shrinks to the leg (inside the box)
    out = mcp_assets.tool_asset_sheet(text, mode="clay", width=768, focus=[-0.3, -0.3, 0.0, 0.3, 0.3, 0.4])
    line = out[0].text.splitlines()[0]
    assert "framed on 0.040 x 0.040 x 0.400 m" in line and "px per mm: front" in line
    # cut faces: the clipped top of the leg seen from above is a cap, not black
    img = np.asarray(Image.open(head_json(out[0].text)["image"]["path"]).convert("RGB")).astype(int)
    px = 768 // 3
    top = img[28 + px:28 + 2 * px, 0:px]           # the top (+Z) panel: we look into the cut leg
    centre = top[px // 2 - 5:px // 2 + 5, px // 2 - 5:px // 2 + 5].reshape(-1, 3)
    assert centre.min() > 60, centre.mean(0)        # flat grey cap, not unlit black
    assert np.ptp(centre, 0).max() < 12
    # focus by part name takes every .array copy of the part
    out = mcp_assets.tool_asset_sheet(text, mode="clay", width=768, focus="slats")
    line = out[0].text.splitlines()[0]
    assert "x 0.220 x" in line                       # 3 slats: 0.06 + 2 * 0.08 deep


def test_cli_asset_sheet_against(cache_dir, work, capsys):  # noqa: F811
    from patina import cli

    blender_or_skip()
    a = work / "a.asset"
    b = work / "b.asset"
    a.write_text(SMALL)
    b.write_text(SMALL.replace("bevel=0.004", "bevel=0.012"))
    out = work / "ab.png"
    assert cli.main(["sheet", str(b), "--mode", "clay", "--against", str(a), "--width", "768", "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "A/B: columns A" in text and out.is_file()
    assert cli.main(["sheet", str(b), "--mode", "all", "--against", str(a)]) != 0
    assert "E213" in capsys.readouterr().err


# ------------------------------------------------------------------ 3: stats on assets


def _asset_json(t: str) -> dict:
    assert not t.startswith("{")
    return json.loads(t[t.index("\n\n{") + 2:])


def test_asset_stats_parts_materials_and_layer_shares(w, mcp_out):
    from patina import mcp_server
    from patina.mcp_server import ToolError

    half = SMALL.replace('layer("steel_parts", steel, mask=prop.material_mask("steel")),',
                         'layer("steel_parts", steel, mask=prop.material_mask("steel")),\n'
                         '    layer("half", steel, mask=grime * 0 + 0.5),')
    t = mcp_server.tool_stats(half, size=256)
    rep = _asset_json(t)
    assert "covers = the layer's alpha" in t
    L = {x["name"]: x for x in rep["layers"]}
    # a mask of 0.5 everywhere: covers half, any texel has some, none above 0.5
    assert abs(L["half"]["coverage"] - 50) < 1 and L["half"]["any_pct"] > 99 and L["half"]["over_half"] < 1
    # restricted to the cap (steel): the steel layer covers all of it, the paint values are gone
    rep = _asset_json(mcp_server.tool_stats(SMALL, size=256, parts=["cap"]))
    rt = rep["restricted_to"]
    assert rt["parts"] == ["cap"] and 0 < rt["texels"] < rep["covered_texels"]
    steel = next(x for x in rep["layers"] if x["name"] == "steel_parts")
    assert steel["here"]["covers"] > 99 and steel["coverage"] < 50
    met = next(it for it in rep["items"] if it["name"] == "metallic")["components"][""]
    assert met["min"] > 0.99
    rep = _asset_json(mcp_server.tool_stats(SMALL, size=256, materials=["paint"]))
    met = next(it for it in rep["items"] if it["name"] == "metallic")["components"][""]
    assert met["p50"] < 0.01
    with pytest.raises(ToolError) as e:
        mcp_server.tool_stats(SMALL, size=256, parts=["lidd"])
    assert e.value.diagnostics[0].code == "E401"
    with pytest.raises(ToolError) as e:
        mcp_server.tool_stats(SMALL, size=256, parts=["body"], materials=["steel"])
    assert e.value.diagnostics[0].code == "E205"
    with pytest.raises(ToolError):
        mcp_server.tool_stats("g = fbm(freq=4)\nmaterial(base=surface(albedo=g))\n", parts=["x"])


def test_asset_stats_height_has_no_0_1_share(w, mcp_out, work, capsys):
    from patina import cli

    f = work / "s.asset"
    f.write_text(SMALL)
    assert cli.main(["stats", str(f), "--size", "256", "--parts", "body"]) == 0
    out = capsys.readouterr().out
    assert "restricted to parts body" in out
    height = out[out.index("height (") :].splitlines()
    assert "outside 0..1" not in height[2]


# ------------------------------------------------------------------ 7: check_asset lists used slots only


def test_check_asset_lists_only_used_materials(mcp_out):
    from patina import mcp_assets

    text = ('slab = box(size=(0.4, 0.4, 0.1), anchor="bottom_center", material="concrete")\n'
            'hole = cylinder(radius=0.1, height=0.1, material="concrete").at(0, 0, 0.07)\n'
            'footing = boolean(slab, hole, operation="difference", name="footing")\n'
            'cut = boolean(box(size=(0.1, 0.1, 0.1), material="steel"), box(size=(0.05, 0.2, 0.05)), '
            'operation="difference").at(0, 0, 0.3)\n'
            'prop = mesh(parts=[footing, cut])\n')
    doc = json.loads(mcp_assets.tool_check_asset(text))
    assert doc["materials"] == ["concrete", "steel"], doc["materials"]
    doc = json.loads(mcp_assets.tool_check_asset('b = box()\nprop = mesh(parts=[b])\n'))
    assert doc["materials"] == ["default"]


# ------------------------------------------------------------------ 4: the memory estimate


def test_pool_used_peak_ignores_free_textures():
    from patina.core.evaluator import get_evaluator

    ev, _ = get_evaluator()
    pool = ev.pool
    from patina.core.registry import Gray

    a = pool.acquire(Gray, (64, 64))
    pool.release(a)
    base_free = pool.free_bytes
    assert base_free >= 64 * 64 * 4
    pool.used_peak = pool.bytes - pool.free_bytes
    start = pool.used_peak
    b = pool.acquire(Gray, (64, 64))           # reused from the free list: in use again
    assert pool.used_peak == max(start, pool.bytes - pool.free_bytes)
    pool.release(b)


def test_memory_estimate_is_the_same_from_any_size_and_history(w, work):
    from patina.tex.atlas_cli import asset_material_state, asset_stats_values, memory_line

    f = work / "m.asset"
    f.write_text(SMALL)
    peaks = {}
    for size in (512, 256, 128):                  # big first: free textures are left in the pool
        st, res, _ = asset_material_state(str(f), size, worker=w)
        peaks[size] = res.stats["memory"]["peak"]
        line = memory_line(st, res)
        assert "fits up to about" in line
    assert abs(peaks[512] / peaks[256] - 4) < 0.3 and abs(peaks[256] / peaks[128] - 4) < 0.3
    rep, _ = asset_stats_values(str(f), None, 256, None, worker=w)
    assert rep["memory"].split(" at ")[0] == memory_line(*asset_material_state(str(f), 256, worker=w)[:2]).split(" at ")[0]


# ------------------------------------------------------------------ 8: per-copy ids, angle and radius


def test_piece_ids_split_copies_and_weld_split_vertices():
    from types import SimpleNamespace

    from patina.tex.atlas import piece_ids

    # two quads (each two triangles with split vertices at a shared edge) and a separate triangle
    P = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],          # quad A, triangle 1
                  [0, 0, 0], [1, 1, 0], [0, 1, 0],                     # quad A, triangle 2 (split copies)
                  [5, 0, 0], [6, 0, 0], [6, 1, 0]], np.float32)        # piece B
    T = np.array([[0, 1, 2], [4, 5, 6], [7, 8, 9]])
    ids = piece_ids(SimpleNamespace(position=P, triangles=T, tri_part=np.zeros(3, np.uint32)))
    assert list(ids) == [1, 1, 2]
    ids = piece_ids(SimpleNamespace(position=P, triangles=T, tri_part=np.array([0, 1, 1], np.uint32)))
    assert list(ids) == [1, 2, 3]                  # a piece never spans two parts


def test_axis_map_angle_and_radius():
    from patina.tex.atlas import axis_map

    p = np.array([[[1, 0, 0], [0, 2, 0], [-1, 0, 0], [0, -1, 0]]], np.float32)
    assert np.allclose(axis_map(p, "z;0,0,0", "angle"), [[0, 90, 180, 270]], atol=1e-4)
    assert np.allclose(axis_map(p, "z;0,0,0", "radius"), [[1, 2, 1, 1]])
    assert np.allclose(axis_map(p, "z;1,0,0", "radius")[0, 0], 0)
    assert np.allclose(axis_map(p, "x;0,0,0", "angle"), [[0, 0, 0, 180]], atol=1e-4)   # 0 on +y, about x


def test_angle_radius_compile_and_errors():
    from patina.lang.asset import compile_asset

    base = 'c = cylinder(radius=0.2, height=0.5)\nprop = mesh(parts=[c])\n'
    r = compile_asset(base + 'a = prop.angle()\nb = prop.radius(axis="z", center=(0, 0, 0.1))\n'
                             'material(base=surface(albedo=mix("#202020", "#808080", '
                             'a.smoothstep(80, 100) * b.smoothstep(0.1, 0.19))))\n')
    assert r.ok, [d.message for d in r.diagnostics]
    maps = [n["params"] for n in r.ir["nodes"] if n["type"] == "mesh_map"]
    assert {"map": "angle", "select": "z;0,0,0"} in maps and {"map": "radius", "select": "z;0,0,0.1"} in maps
    r = compile_asset(base + 'a = prop.angle(axis="w")\nmaterial(base=surface(albedo=a))\n')
    assert "E205" in [d.code for d in r.diagnostics]
    r = compile_asset(base + 'a = prop.radius(center=1)\nmaterial(base=surface(albedo=a))\n')
    assert "E204" in [d.code for d in r.diagnostics]
    r = compile_asset(base + 'g = tile_random(prop.piece_id).value\nmaterial(base=surface(roughness=g))\n')
    assert r.ok, [d.message for d in r.diagnostics]


def test_piece_id_gives_each_array_copy_its_own_value(w, work):
    from patina.tex.atlas_cli import asset_stats_values

    f = work / "slats.asset"
    f.write_text('slat = box(size=(0.5, 0.06, 0.02), bevel=0.003).array(5, step=(0, 0.08, 0))\n'
                 'ring = cylinder(radius=0.2, height=0.1, segments=32).at(0, 1, 0)\n'
                 'prop = mesh(parts=[slat, ring], uv=atlas(resolution=256))\n'
                 'pid = prop.piece_id\ntone = tile_random(pid).value\n'
                 'ang = prop.angle(center=(0, 1, 0)) * prop.part_mask("ring")\n'
                 'material(base=surface(albedo=mix("#202020", "#c0c0c0", tone), roughness=0.5))\n')
    rep, _ = asset_stats_values(str(f), ["pid", "ang"], 256, None, worker=w, parts=["slat"])
    pid = next(it for it in rep["items"] if it["name"] == "pid")
    assert pid["distinct_ids"] == 5                # five slats, five pieces
    rep, _ = asset_stats_values(str(f), ["ang"], 256, None, worker=w, parts=["ring"])
    c = rep["items"][0]["components"][""]
    assert c["min"] < 10 and c["max"] > 350        # the full turn around the ring's own axis


# ------------------------------------------------------------------ 6: marks and noise under a texel


THIN = '''
body = box(size=(0.5, 0.3, 0.25), anchor="bottom_center", bevel=0.003, material="paint")
prop = mesh(parts=[body], uv=atlas(resolution=1024))
scr = scratches3d(prop.position, prop.normal_ws, density=400, length=(0.03, 0.1), width=0.0005, seed=3)
grain = fbm3d(prop.position, scale=400, octaves=3, mode="ridged", seed=4)
soft = fbm3d(prop.position, scale=20, octaves=8, seed=5)
material(base=surface(albedo=mix("#603030", "#a06060", soft), roughness=0.5 + 0.2 * grain), layers=[
    layer("scratch", surface(albedo="#c0c0c0"), mask=scr.threshold(0.5)),
])
'''


def test_subtexel_scratches_and_noise(w, work):
    from patina.tex.atlas_cli import asset_material_state, asset_stats_values

    f = work / "thin.asset"
    f.write_text(THIN)
    st, res, warns = asset_material_state(str(f), 256, worker=w)
    by = {}
    for d in warns:
        by.setdefault(d.code, []).append(d)
    assert "W210" in by
    hint = by["W210"][0].hint
    assert "scratches3d(width=0.0005 m)" in hint and "texels wide" in hint and "from atlas size" in hint
    w311 = [d for d in by.get("W311", []) if "scale=400" in d.message]
    assert w311 and "ridged" in w311[0].message and "shows from atlas size" in w311[0].hint
    assert not any("scale=20" in d.message for d in by.get("W311", []))
    rep, _ = asset_stats_values(str(f), ["soft", "scr"], 256, None, worker=w)
    items = {it["name"]: it for it in rep["items"]}
    assert any("octaves" in n and "average out" in n for n in items["soft"].get("notes", []))
    assert any("scratches3d" in n for n in items["scr"].get("notes", []))


def test_subtexel_small_layer_gets_w210():
    from patina.tex import atlas_notes

    doc = {"nodes": [
        {"id": "n0", "type": "scratches3d", "params": {"width": 0.0004}, "inputs": {}},
        {"id": "n1", "type": "threshold", "params": {"level": 0.5}, "inputs": {"x": "n0.out"}},
        {"id": "n2", "type": "layer", "params": {"name": "s"}, "inputs": {"mask": "n1.out"}},
        {"id": "n3", "type": "fbm3d", "params": {"scale": 3.0, "octaves": 5}, "inputs": {}},
    ]}
    warns = []
    mat = {"layers": [{"name": "s", "node": "n2", "small": True, "coverage": 0.01}]}
    notes = atlas_notes.apply(doc, mat, warns, density=500.0, size=512, resolution=2048)
    assert [x["code"] for x in warns] == ["W210"] and "from atlas size 4096 px" in warns[0]["hint"]
    assert notes == {}                              # 3 cycles per metre at 500 texels per metre is fine


# ------------------------------------------------------------------ 9: paths, shape recipes, the chipped-paint idiom


def _asset_mesh(text: str):
    from patina.lang.asset import compile_asset

    r = compile_asset(text, require_mesh=True)
    assert r.ok, [d.message for d in r.diagnostics]
    return r


def test_spiral_path_and_joined_paths():
    r = _asset_mesh('s = sweep(circle(r=0.005), spiral(0.06, 0.012, 1.25, center=(0.06, 0, 0.2), start=180))\n'
                    'prop = mesh(parts=[s])\n')
    path = r.ir["mesh"]["parts"][0]["shape"]["args"]["path"]
    assert len(path) == 31                                   # 24 per turn x 1.25, plus the first point
    assert np.allclose(path[0], [0, 0, 0.2]) and np.allclose(path[-1], [0.06, 0, 0.2 - 0.012], atol=1e-9)   # 630 deg: below the centre
    assert all(abs(p[1]) < 1e-12 for p in path)              # flat in the XZ plane
    r = _asset_mesh('s = sweep(rect((0.01, 0.04)), [(0, 0, 0.8), (0, 0, 0.2)] + spiral(0.06, 0.012, 1.25, '
                    'center=(0.06, 0, 0.2), start=180))\nprop = mesh(parts=[s])\n')
    path = r.ir["mesh"]["parts"][0]["shape"]["args"]["path"]
    assert len(path) == 32 and path[1] == [0.0, 0.0, 0.2]     # the join point is kept once
    r = _asset_mesh('s = sweep(circle(r=0.005), spiral(0.05, 0.05, 2, plane="xy", rise=0.3, segments=8))\n'
                    'prop = mesh(parts=[s])\n')
    path = np.array(r.ir["mesh"]["parts"][0]["shape"]["args"]["path"])
    assert len(path) == 17 and np.allclose(np.hypot(path[:, 0], path[:, 1]), 0.05) and path[-1, 2] == 0.3


def test_spiral_and_list_errors():
    from patina.lang.asset import compile_asset

    for src, code in [('p = spiral(0.1, 0.1, 0)\n', "E205"), ('p = spiral(0.1, 0.1, 1, plane="xw")\n', "E205"),
                      ('p = spiral(0.1, 0.1, 50, segments=256)\n', "E205"), ('p = [(0, 0, 0)] + 1\n', "E204")]:
        r = compile_asset(src + 'prop = mesh(parts=[box()])\n')
        assert code in [d.code for d in r.diagnostics], (src, [d.message for d in r.diagnostics])
    r = compile_asset('s = sweep(circle(r=0.01), [(0, 0, 0)] + [(0, 0, 0)])\nprop = mesh(parts=[s])\n')
    assert not r.ok


def test_asset_ops_document_paths_and_shape_recipes():
    from patina.lang import asset_ops

    ops = {o["name"]: o for o in asset_ops.listing()["ops"]}
    assert ops["spiral"]["group"] == "path"
    assert "open" in ops["lathe"]["description"] and "least aligned" in ops["sweep"]["description"]
    for name, needle in [("lathe", "intersect"), ("sweep", "-> +Y"), ("spiral", "Helix"), ("boolean", "sphere")]:
        assert needle in asset_ops.describe_text(name), name


def test_sweep_frame_as_documented(w):
    from patina.lang.asset import compile_asset
    from patina.mesh.build import build_record

    def size(path):
        r = compile_asset(f's = sweep(rect((0.1, 0.02)), {path})\nprop = mesh(parts=[s])\n')
        assert r.ok
        b = build_record(r.ir["mesh"], worker=w, use_cache=False)
        return np.round(b.summary()["bounds"]["size"], 4).tolist()

    assert size("[(0, 0, 0), (1, 0, 0)]") == [1.0, 0.1, 0.02]      # along +X: profile x on Y, y on Z
    assert size("[(0, 0, 0), (0, 1, 0)]") == [0.1, 1.0, 0.02]      # along +Y: x on X, y on Z
    assert size("[(0, 0, 0), (0, 0, 1)]") == [0.1, 0.02, 1.0]      # along +Z: x on X, y on Y


def test_staves_recipe_is_closed_with_twenty_pieces(w):
    from patina.lang.asset import compile_asset
    from patina.mesh.build import build_record
    from patina.tex.atlas import piece_ids

    r = compile_asset(
        'ring = lathe(polygon([(0.27, 0), (0.30, 0), (0.30, 0.8), (0.27, 0.8)]), segments=96, material="wood")\n'
        'sector = extrude(polygon([(0, 0), (0.4, -0.06), (0.4, 0.06)]), depth=0.9).at(0, 0, -0.05)\n'
        'staves = boolean(ring, sector.radial(20), "intersect")\nprop = mesh(parts=[staves])\n')
    assert r.ok, [d.message for d in r.diagnostics]
    b = build_record(r.ir["mesh"], worker=w, use_cache=False)
    s = b.summary()
    assert s["manifold"] and b.materials == ["wood"]
    a = b.arrays
    from types import SimpleNamespace
    ids = piece_ids(SimpleNamespace(position=a["position"], triangles=a["triangles"], tri_part=a["tri_part"]))
    assert len(set(ids.tolist())) == 20


def test_chipped_paint_example_compiles():
    from patina.lang.asset import compile_asset_file

    r = compile_asset_file(REPO / "examples" / "assets" / "chipped_paint.asset")
    assert r.ok and not [d for d in r.diagnostics if d.code.startswith("W")], [d.message for d in r.diagnostics]
