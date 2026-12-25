"""The asset tools of the MCP server (patina/mcp_assets.py) and the list_ops source of truth.

Calls go through the SDK's in-memory transport like tests/test_mcp_server.py. Tests that build meshes need
the pinned Blender (skipped without it) and use a private disk cache, so the Blender worker really runs.
test_stdio_end_to_end starts the server as a subprocess and drives build -> sheet -> render -> export of
ammo_crate.asset over stdio with the MCP client library.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import uuid
from pathlib import Path

import pytest

mcp = pytest.importorskip("mcp")

import anyio  # noqa: E402
from mcp.shared.memory import create_connected_server_and_client_session  # noqa: E402
from mesh_helpers import blender_or_skip, cache_dir  # noqa: E402,F401  (fixture)

from patina import mcp_server as M  # noqa: E402
from patina.lang import asset as A  # noqa: E402
from patina.lang import asset_ops as O  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
ASSETS = REPO / "tests" / "recipes_assets"
CRATE = ASSETS / "ammo_crate.asset"
ASSET_TOOLS = {"list_ops", "check_asset", "build_mesh", "asset_sheet", "render_asset", "export_asset"}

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


@pytest.fixture(autouse=True)
def out_dir(monkeypatch):
    d = REPO / "out" / f"test-mcp-assets-{uuid.uuid4().hex[:8]}"
    d.mkdir(parents=True)
    monkeypatch.setenv(M.OUT_ENV, str(d))
    monkeypatch.setenv("PATINA_DEVICE", "cpu")
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture(scope="module", autouse=True)
def no_warm_worker_left():
    """Each module starts and ends without a warm worker (it holds the cache root it was made with)."""
    from patina.mesh import pipeline as PL
    from patina.mesh.client import close_warm_worker

    close_warm_worker()
    yield
    close_warm_worker()
    PL.PACK_MEMO = None


@pytest.fixture
def blender(cache_dir):  # noqa: F811
    from patina.mesh.client import close_warm_worker

    blender_or_skip()
    close_warm_worker()          # a fresh worker under this module's cache root
    return cache_dir


def call(tool: str, **args):
    async def go():
        async with create_connected_server_and_client_session(M.build_server()._mcp_server) as s:
            return await s.call_tool(tool, args)

    return anyio.run(go)


def texts(res) -> list[str]:
    return [c.text for c in res.content if c.type == "text"]


def images(res):
    return [c for c in res.content if c.type == "image"]


def answer_json(res) -> dict:
    t = texts(res)[0]
    try:
        return json.loads(t)
    except ValueError:
        return json.loads(t[t.rindex("\n\n{") + 2:])


def codes(doc) -> list[str]:
    return [d["code"] for d in doc["diagnostics"]]


def no_traceback(res):
    for t in texts(res):
        assert "Traceback" not in t and 'File "' not in t


# --------------------------------------------------------------------------- tool list


def test_asset_tools_are_listed():
    async def go():
        async with create_connected_server_and_client_session(M.build_server()._mcp_server) as s:
            return await s.list_tools()

    tools = {t.name: t for t in anyio.run(go).tools}
    assert ASSET_TOOLS <= set(tools)
    for name in ASSET_TOOLS:
        t = tools[name]
        assert t.outputSchema is None and t.description
    assert tools["export_asset"].inputSchema["required"] == ["recipe", "out_dir"]
    assert set(tools["asset_sheet"].inputSchema["properties"]) >= {"recipe", "mode", "size", "base_dir"}


# --------------------------------------------------------------------------- list_ops and its source of truth


def test_every_language_op_has_a_description_and_nothing_else():
    known = set(A.SIGS) | set(A.SHAPE_METHODS) | set(A.MESH_METHODS)
    assert set(O.DESCRIPTIONS) == known
    assert set(O.METHOD_SIGNATURES) == set(A.SHAPE_METHODS) | set(A.MESH_METHODS)
    assert set(O.METHOD_UNITS) == set(A.SHAPE_METHODS) | set(A.MESH_METHODS)
    assert set(O.MAP_DESCRIPTIONS) == set(A.ALWAYS_MAPS) | set(A.BAKE_MAPS)


def test_every_numeric_parameter_has_a_unit():
    for op in O.mesh_ops():
        if op["name"] not in A.SIGS:
            continue
        kinds = {p[0]: p[1] for p in A.SIGS[op["name"]]}
        for p in op["params"]:
            if kinds[p["name"]] in O.NUMERIC_KINDS:
                assert p["unit"], f"{op['name']}({p['name']}) has no unit"


def test_listing_signatures_come_from_sigs():
    ops = {o["name"]: o for o in O.listing()["ops"]}
    for name, params in A.SIGS.items():
        sig = ops[name]["signature"]
        for p in params:
            assert p[0] in sig, (name, p[0])
    assert ops["box"]["signature"].startswith("box(size=(1, 1, 1), anchor=\"center\"")
    assert 'material="default"' in ops["box"]["signature"]
    assert "texel_density=None" in ops["atlas"]["signature"]
    for name in ("fbm3d", "worley3d", "triplanar"):
        assert ops[name]["group"] == "texture"
    assert "cycles per metre" in json.dumps(ops["fbm3d"])


def test_list_ops_tool():
    res = call("list_ops")
    assert not res.isError
    text = texts(res)[0]
    for name in list(A.SIGS) + list(A.SHAPE_METHODS) + list(A.MESH_METHODS) + ["fbm3d", "worley3d", "triplanar"]:
        assert name in text
    for m in A.ALWAYS_MAPS + A.BAKE_MAPS:
        assert f"prop.{m}" in text
    assert "list_nodes" in text
    doc = json.loads(texts(call("list_ops", group="profile", as_json=True))[0])
    assert {o["name"] for o in doc["ops"]} == set(A.PROFILES)
    bad = json.loads(texts(call("list_ops", group="nope"))[0])
    assert codes(bad) == ["E205"] and "part" in bad["diagnostics"][0]["hint"]


def test_patina_ops_cli(capsys):
    from patina import cli

    assert cli.main(["ops"]) == 0
    assert capsys.readouterr().out == O.listing_text()
    assert cli.main(["ops", "--json", "--group", "part"]) == 0
    assert {o["name"] for o in json.loads(capsys.readouterr().out)["ops"]} == set(A.PRIMITIVES)
    assert cli.main(["ops", "--group", "nope"]) == 1


def test_asset_ops_doc_is_current():
    doc = REPO / "docs" / "asset-ops.md"
    assert doc.read_text(encoding="utf-8") == O.markdown(), \
        "regenerate: .venv/bin/python -m patina.lang.asset_ops > docs/asset-ops.md"


# --------------------------------------------------------------------------- check_asset (no Blender)


def test_check_asset_path():
    doc = answer_json(call("check_asset", recipe=str(CRATE)))
    assert doc["ok"] and doc["mesh_builds"]
    assert doc["parts"] == ["body", "lid", "ribs", "latch"]
    assert doc["materials"] == ["paint", "steel"]
    assert doc["bake"] == ["ao", "edge_convex", "edge_concave"]
    assert doc["has_material"] and doc["export"]["replaces"] == "mesh_683E86E4F49FBCCE"
    assert doc["recipe_path"] == str(CRATE)
    # check() hands .asset paths to check_asset
    assert answer_json(call("check", recipe=str(CRATE)))["parts"] == doc["parts"]


def test_check_asset_text_with_base_dir(out_dir):
    text = CRATE.read_text(encoding="utf-8")
    doc = answer_json(call("check_asset", recipe=text, base_dir=str(ASSETS)))
    assert doc["ok"], doc["text"]
    p = Path(doc["recipe_path"])
    assert p.parent == out_dir / "recipes" and p.suffix == ".asset" and p.read_text(encoding="utf-8") == text
    assert doc["base_dir"] == str(ASSETS)


def test_check_asset_errors_have_codes_spans_and_the_saved_file(out_dir):
    bad = SMALL.replace("segments=16", "segmnts=16")
    doc = answer_json(call("check_asset", recipe=bad, base_dir=str(ASSETS)))
    assert not doc["ok"] and not doc["mesh_builds"]
    d = doc["diagnostics"][0]
    assert d["code"] == "E202" and "segments" in d["hint"]
    assert d["span"][0] == 3                         # line of the cylinder
    assert d["file"] == doc["recipe_path"]           # the saved file, not the base_dir alias
    assert Path(d["file"]).is_file()


def test_check_asset_texture_side_error_still_builds():
    doc = answer_json(call("check_asset", recipe=SMALL.replace("material(base=paint,", "material(relief=0.01, "
                                                                                    "base=paint,")))
    assert "E301" in codes(doc) and not doc["ok"]
    assert doc["mesh_builds"]


def test_check_asset_path_errors(out_dir):
    assert codes(answer_json(call("check_asset", recipe=str(out_dir / "missing.asset")))) == ["E601"]
    assert codes(answer_json(call("check_asset", recipe=str(CRATE), base_dir=str(ASSETS)))) == ["E213"]
    assert codes(answer_json(call("check_asset", recipe=SMALL, base_dir=str(out_dir / "nope")))) == ["E601"]
    assert codes(answer_json(call("check_asset", recipe="  "))) == ["E209"]


def test_texture_tools_point_asset_paths_to_the_asset_tools():
    for tool, args in (("render", {}), ("inspect", {"targets": ["albedo"]})):
        res = call(tool, recipe=str(CRATE), **args)
        doc = answer_json(res)
        assert codes(doc) == ["E213"] and "build_mesh" in doc["diagnostics"][0]["hint"]
        assert not images(res)


def test_argument_errors_need_no_blender(out_dir):
    assert codes(answer_json(call("asset_sheet", recipe=str(CRATE), mode="sketch"))) == ["E205"]
    assert codes(answer_json(call("asset_sheet", recipe=str(CRATE), mode="clay", texture="ao"))) == ["E213"]
    assert codes(answer_json(call("asset_sheet", recipe=str(CRATE), width=100))) == ["E205"]
    assert codes(answer_json(call("asset_sheet", recipe=str(CRATE), size=300))) == ["E205"]
    assert codes(answer_json(call("render_asset", recipe=str(CRATE), size=8192))) == ["E205"]
    assert codes(answer_json(call("export_asset", recipe=str(CRATE), out_dir=""))) == ["E601"]
    assert codes(answer_json(call("export_asset", recipe=str(CRATE), out_dir=str(out_dir / "x"),
                                  profile="png"))) == ["E603"]


MODEL = "walk = bar_grating(width=0.4, length=0.4)\nmodel([walk.at(0, 0, 0.5)])\n"


def test_a_model_needs_no_blender(out_dir):
    """The same tools take a recipe with model([...]): no Blender, and its own textures."""
    doc = answer_json(call("check_asset", recipe=MODEL))
    assert doc["ok"] and doc["kind"] == "model" and doc["parts"] == ["walk"] and doc["mesh_builds"]
    r = call("build_mesh", recipe=MODEL)
    assert answer_json(r)["summary"]["triangles"] > 100 and "0.40 x" in texts(r)[0]
    r = call("asset_sheet", recipe=MODEL, width=512, size=256)
    doc = answer_json(r)
    assert doc["mode"] == "material" and Path(doc["image"]["path"]).is_file() and images(r)
    assert answer_json(call("asset_sheet", recipe=MODEL, mode="clay", width=512, focus="walk"))["mode"] == "clay"
    doc = answer_json(call("export_asset", recipe=MODEL, out_dir=str(out_dir / "x"), format="glb", size=256, name="walk"))
    assert (out_dir / "x" / "walk.glb").is_file() and "256 px textures" in doc["summary"]
    for tool, more, code in (("asset_sheet", {"mode": "wire"}, "E213"), ("asset_sheet", {"focus": "lid"}, "E401"), ("export_asset", {"out_dir": str(out_dir / "y"), "subsets": "parts"}, "E603"),
                             ("render_asset", {}, "E417"), ("stats", {}, "E417")):
        r = call(tool, recipe=MODEL, **more)
        assert '"ok": false' in texts(r)[0] and code in texts(r)[0], (tool, texts(r)[0])
    assert "patina look" in texts(r)[0]


def test_render_asset_without_material_is_e209():
    text = 'body = box(size=(0.2, 0.2, 0.2))\nprop = mesh(parts=[body])\n'
    res = call("render_asset", recipe=text)
    no_traceback(res)
    assert "E209" in codes(answer_json(res))


# --------------------------------------------------------------------------- with Blender


def test_build_mesh(blender, out_dir):
    res = call("build_mesh", recipe=str(CRATE), save_npz=True)
    no_traceback(res)
    doc = answer_json(res)
    assert doc["ok"], doc["text"]
    s = doc["summary"]
    assert s["triangles"] == 388 and s["parts"] == {"body": 108, "lid": 108, "ribs": 96, "latch": 76}
    assert s["materials"] == {"paint": 312, "steel": 76}
    assert s["manifold"] and s["sharp_edges"]["convex"] == 268
    assert s["bounds"]["size"] == pytest.approx([0.606, 0.312, 0.28], abs=1e-4)
    uv = doc["uv"]
    assert uv["resolution"] == 2048 and uv["overlap_texels"] == 0 and 0.3 < uv["utilisation"] < 1
    assert uv["islands"] > 10 and uv["texel_density_px_per_m"] > 100
    assert Path(doc["npz"]).is_file()
    assert doc["worker"]["running"] and doc["worker"]["starts"] == 1
    assert texts(res)[0].startswith("built ") and "utilisation" in texts(res)[0]


def test_worker_stays_warm_between_calls(blender):
    first = answer_json(call("build_mesh", recipe=SMALL, no_cache=True))
    second = answer_json(call("build_mesh", recipe=SMALL, no_cache=True))
    assert first["ok"] and second["ok"]
    assert first["worker"]["pid"] == second["worker"]["pid"]
    assert second["worker"]["starts"] == first["worker"]["starts"] == 1
    assert not second["cached"]


def test_build_mesh_compile_error_has_a_span():
    res = call("build_mesh", recipe='a = box(size=(0.2, 0.2, 0.2), bevel=0.15)\nprop = mesh(parts=[a])\n')
    no_traceback(res)
    doc = answer_json(res)
    assert not doc["ok"] and codes(doc) == ["E205"] and doc["diagnostics"][0]["span"][:2] == [1, 5]


def test_worker_failure_is_a_diagnostic(monkeypatch):
    """A geometry error from Blender (E_GEOMETRY) comes back as E402 on the part, never a traceback."""
    from patina.mesh import build as B
    from patina.mesh.client import WorkerError

    def boom(*a, **k):
        raise WorkerError("E_GEOMETRY", "boolean failed: the result is empty", "body")

    monkeypatch.setattr(B, "build_record", boom)
    res = call("build_mesh", recipe=SMALL.replace("body = box", "body = box"), no_cache=True)
    no_traceback(res)
    doc = answer_json(res)
    assert codes(doc) == ["E402"] and "boolean failed" in doc["diagnostics"][0]["message"]


def test_asset_sheet_modes(blender, out_dir):
    res = call("asset_sheet", recipe=SMALL, size=256, width=768)
    no_traceback(res)
    assert len(images(res)) == 1
    head = answer_json(res)
    assert head["ok"] and head["mode"] == "clay" and Path(head["image"]["path"]).is_file()
    assert head["image"]["size"][0] == 768
    assert "triangles" in texts(res)[0]
    res = call("asset_sheet", recipe=SMALL, mode="material", size=256, width=768)
    head = answer_json(res)
    assert head["mode"] == "material" and len(images(res)) == 1
    assert "seams:" in texts(res)[0] and "layer wear" in texts(res)[0]
    res = call("asset_sheet", recipe=SMALL, mode="textured", texture="edge_convex", size=256, width=768)
    assert answer_json(res)["ok"] and len(images(res)) == 1


def test_render_asset(blender):
    res = call("render_asset", recipe=SMALL, size=256)
    no_traceback(res)
    doc = answer_json(res)
    assert doc["ok"] and doc["size"] == 256
    assert set(doc["files"]) == {"albedo", "normal", "roughness", "metallic", "height", "ao"}
    assert all(Path(p).is_file() for p in doc["files"].values())
    assert doc["seams"]["checked"] > 0 and set(doc["seams"]["ratio"]) >= {"albedo", "height"}
    assert [L["name"] for L in doc["layers"]] == ["steel_parts", "wear"]
    assert len(images(res)) == 1 and Path(doc["channels_image"]).is_file()


def test_render_asset_text_resolves_tiles_from_base_dir(blender):
    text = CRATE.read_text(encoding="utf-8")
    missing = answer_json(call("render_asset", recipe=text, size=128))
    assert "E304" in codes(missing)
    assert all(d["file"] == missing["diagnostics"][0]["file"] for d in missing["diagnostics"])
    doc = answer_json(call("render_asset", recipe=text, size=128, base_dir=str(ASSETS)))
    assert doc["ok"], doc["text"]


def test_export_asset(blender, out_dir):
    dest = out_dir / "export"
    res = call("export_asset", recipe=SMALL, out_dir=str(dest), format="usda+glb", size=256, name="small_crate",
               replaces="mesh_0123456789ABCDEF")
    no_traceback(res)
    doc = answer_json(res)
    assert doc["ok"], doc["text"]
    names = {Path(f["path"]).name for f in doc["files"]}
    assert {"mod.usda", "asset.usda", "material.usda", "small_crate.glb"} <= names
    assert all(Path(f["path"]).is_file() for f in doc["files"])
    assert doc["settings"]["replaces"] == "mesh_0123456789ABCDEF" or \
        doc["settings"].get("mesh_hash") == "0123456789ABCDEF"
    assert "mesh_0123456789ABCDEF" in (dest / "mod.usda").read_text()


# --------------------------------------------------------------------------- the real server over stdio


def test_stdio_end_to_end(blender, out_dir):
    """A client with only the MCP tools: list_ops -> check_asset -> build_mesh -> asset_sheet (clay, material)
    -> render_asset -> export_asset (USD mod + GLB) of ammo_crate.asset, over stdio against a real
    `python -m patina.mcp_server` process. The Blender worker it keeps warm exits with it."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = dict(os.environ, PYTHONPATH=str(REPO), PATINA_DEVICE="cpu", PATINA_CACHE_DIR=str(blender / "e2e"))  # cold: Blender builds
    params = StdioServerParameters(command=sys.executable,
                                   args=["-m", "patina.mcp_server", "--out", str(out_dir / "server")],
                                   env=env, cwd=str(REPO))
    log: list[str] = []
    worker_pid = None

    async def go():
        nonlocal worker_pid
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                names = {t.name for t in (await s.list_tools()).tools}
                assert ASSET_TOOLS <= names
                log.append(f"tools: {len(names)}")

                guide = (await s.call_tool("guide", {"topic": "mesh"})).content[0].text
                assert "## Mesh assets: the workflow" in guide

                ops = (await s.call_tool("list_ops", {})).content[0].text
                assert "box(" in ops and "fbm3d(" in ops
                log.append("list_ops ok")

                text = CRATE.read_text(encoding="utf-8")
                chk = answer_json(await s.call_tool("check_asset", {"recipe": text, "base_dir": str(ASSETS)}))
                assert chk["ok"] and chk["mesh_builds"], chk["text"]
                log.append(f"check_asset: parts {chk['parts']}")

                b = answer_json(await s.call_tool("build_mesh", {"recipe": text, "base_dir": str(ASSETS)}))
                assert b["ok"] and b["summary"]["triangles"] == 388 and b["uv"]["overlap_texels"] == 0
                worker_pid = b["worker"]["pid"]
                assert worker_pid and b["worker"]["running"]
                log.append(f"build_mesh: {b['summary']['triangles']} triangles, utilisation "
                           f"{b['uv']['utilisation']}, worker pid {worker_pid}")

                for mode in ("clay", "material"):
                    res = await s.call_tool("asset_sheet", {"recipe": text, "base_dir": str(ASSETS), "mode": mode,
                                                            "size": 256, "width": 1024})
                    head = answer_json(res)
                    assert head["ok"] and len(images(res)) == 1 and Path(head["image"]["path"]).is_file()
                    log.append(f"asset_sheet {mode}: {head['image']['sent_size']} {head['image']['sent_format']}")

                res = await s.call_tool("render_asset", {"recipe": text, "base_dir": str(ASSETS), "size": 256})
                rd = answer_json(res)
                assert rd["ok"] and len(rd["files"]) == 6 and len(images(res)) == 1
                log.append(f"render_asset: seams {rd['seams']['ratio']}")

                dest = out_dir / "crate_export"
                ex = answer_json(await s.call_tool("export_asset", {
                    "recipe": text, "base_dir": str(ASSETS), "out_dir": str(dest), "format": "usda+glb",
                    "size": 256, "name": "ammo_crate"}))
                assert ex["ok"], ex["text"]
                names = {Path(f["path"]).name for f in ex["files"]}
                assert {"mod.usda", "asset.usda", "material.usda", "ammo_crate.glb"} <= names
                assert "mesh_683E86E4F49FBCCE" in (dest / "mod.usda").read_text()
                log.append(f"export_asset: {ex['summary']}")

                again = answer_json(await s.call_tool("build_mesh", {"recipe": text, "base_dir": str(ASSETS)}))
                assert again["worker"]["pid"] == worker_pid and again["worker"]["starts"] == 1

    async def bounded():
        with anyio.fail_after(600):
            await go()

    anyio.run(bounded)
    print("\n".join(log))
    # the server is gone, and the Blender worker with it
    import time

    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            os.kill(worker_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.2)
    else:
        pytest.fail(f"the Blender worker {worker_pid} outlived the server")


def test_worker_started_from_a_short_lived_thread_survives(blender):
    """PR_SET_PDEATHSIG is per thread: a worker forked by a pool thread would die when that thread exits.
    The client forks from a long-lived spawner thread instead (internals 5.1)."""
    import threading
    import time

    from patina.mesh.client import Worker

    w = Worker()
    try:
        t = threading.Thread(target=w.start)
        t.start()
        t.join()
        time.sleep(1.0)
        assert w.proc is not None and w.proc.poll() is None, "the worker died with the thread that started it"
        assert w.call("ping")["ok"]
        assert w.starts == 1
    finally:
        w.close()
