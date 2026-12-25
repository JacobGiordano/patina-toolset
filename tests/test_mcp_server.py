"""The patina MCP server (patina/mcp_server.py): every tool through a real MCP client session.

The calls go through the SDK's in-memory transport, so they take the same path as a stdio client
(argument validation, content conversion, structured output). bench/mcp_smoke.py drives the real
`patina-mcp` process over stdio; test_stdio_smoke runs it.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import types
import uuid
from pathlib import Path

import pytest

mcp = pytest.importorskip("mcp")

import anyio  # noqa: E402
from mcp.shared.memory import create_connected_server_and_client_session  # noqa: E402
from PIL import Image  # noqa: E402

from patina import cli  # noqa: E402
from patina import mcp_server as M  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
PRESET = REPO / "presets" / "scaling_rust.pat"
BAD = REPO / "tests" / "recipes_bad"
TOOLS = {"guide", "list_nodes", "describe_node", "list_presets", "get_preset", "check", "render", "inspect",
         "stats", "export", "start", "measure", "compare", "look"}

SMALL = '''
grain = fbm(freq=4, seed=1).levels(0.3, 0.7)
base  = surface(albedo=mix("#3c432e", "#585c47", grain), roughness=0.4 + 0.3 * grain, height=grain)
paint = surface(albedo="#2f5d3a", roughness=0.5)
material(relief=0.01, base=base, layers=[
    layer("paint", paint, mask=grain.smoothstep(0.45, 0.55), height=add(thickness=0.05)),
])
'''


@pytest.fixture(autouse=True)
def out_dir(monkeypatch):
    """A scratch output folder inside the git-ignored out/, removed afterwards."""
    d = REPO / "out" / f"test-mcp-{uuid.uuid4().hex[:8]}"
    d.mkdir(parents=True)
    monkeypatch.setenv(M.OUT_ENV, str(d))
    monkeypatch.setenv("PATINA_DEVICE", "cpu")
    yield d
    shutil.rmtree(d, ignore_errors=True)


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
    """The JSON object in the first text block (whole, or after the readout)."""
    t = texts(res)[0]
    try:
        return json.loads(t)
    except ValueError:
        return json.loads(t[t.rindex("\n\n{") + 2:])


def assert_no_traceback(res):
    for t in texts(res):
        assert "Traceback" not in t and 'File "' not in t


def decode(img) -> Image.Image:
    data = base64.b64decode(img.data)
    im = Image.open(io.BytesIO(data))
    im.load()
    return im


# --------------------------------------------------------------------------- server shape


def test_tool_list_and_no_structured_output():
    async def go():
        async with create_connected_server_and_client_session(M.build_server()._mcp_server) as s:
            return await s.list_tools()

    tools = anyio.run(go).tools
    assert {t.name for t in tools} >= TOOLS     # the asset tools: tests/test_mcp_assets.py
    for t in tools:
        assert t.outputSchema is None, f"{t.name} has structured output (base64 duplication pitfall)"
        assert t.description
    render = next(t for t in tools if t.name == "render")
    assert set(render.inputSchema["properties"]) >= {"recipe", "view", "size", "against"}
    assert render.inputSchema["required"] == ["recipe"]


def test_guide_tool_and_cli_agree(capsys):
    res = call("guide")
    assert not res.isError
    text = texts(res)[0]
    assert text == cli.guide_text()
    for section in ("## Remake a picture", "patina start", "patina compare", "@pixel", "height_max", "docs/authoring.md"):
        assert section in text
    assert cli.main(["guide"]) == 0
    assert capsys.readouterr().out == text
    assert len(text.splitlines()) <= 130  # read at every start of a session: what is longer goes to the other pages


def test_guide_pages(capsys):
    for topic, sections in {"materials": ("masonry", "wood_grain"), "layers": ("## The language", "Height modes"), "mesh": ("## Mesh assets: the workflow",),
                            "checks": ("## Reading the sheet", "## Common mistakes")}.items():
        text = texts(call("guide", topic=topic))[0]
        assert text == cli.guide_text(topic) and f"patina guide {topic}" in cli.guide_text()
        assert all(s in text for s in sections)
    assert "there are: layers" in texts(call("guide", topic="nope"))[0]


def test_the_first_page_names_only_what_exists():
    from patina.core.diagnostics import format_text  # noqa: F401
    from patina.preview import measure as ME

    text = cli.guide_text()
    known = Path(ME.__file__).read_text(encoding="utf-8")
    for name in set(re.findall(r"\bm_[a-z_]+", text)) - {"m_rust"}:
        assert re.search(rf"\b{name}\b", known), name
    table = text[text.index("## Tools"):text.index("## What makes it look real")]
    names = {n for cell in re.findall(r"^\|[^|]*\|(.*)\|$", table, re.M) for n in re.findall(r"`([a-z_]+)(?:\(|`)", cell)} - {"m_tone", "bar", "poly"}
    found, _ = cli.describe_sigs(sorted(names))
    assert {s.name for s in found} == names


def test_start_measure_and_compare(out_dir):
    import numpy as np
    from PIL import Image

    listed = texts(call("start"))[0]
    assert "asphalt" in listed and "lawn" in listed
    rng = np.random.default_rng(1)
    Image.fromarray((rng.random((32, 32, 3)) * 30 + 90).astype("uint8")).save(out_dir / "o.png")
    res = call("measure", original=str(out_dir / "o.png"), folder=str(out_dir / "r"))
    assert not res.isError and (out_dir / "r" / "original.measured.pat").is_file(), texts(res)
    res = call("compare", recipe=SMALL, original=str(out_dir / "o.png"), size=128)
    assert "NEXT" in texts(res)[0] and any(c.type == "image" for c in res.content), texts(res)
    res = call("start", name="asphalt", original=str(out_dir / "o.png"), folder=str(out_dir / "s"), options="--size 128")
    assert (out_dir / "s" / "recipe.pat").is_file() and "Turn these first" in texts(res)[0], texts(res)
    assert "E100" in texts(call("start", name="asphalt", original=str(out_dir / "o.png"), folder=str(out_dir / "s")))[0]


def test_guide_examples_compile():
    from patina.lang import compile_recipe

    pages = [cli.guide_text(t) for t in (None, "layers", "mesh")]
    blocks = [b for p in pages for b in re.findall(r"```python\n(.*?)```", p, re.S)]
    assert len(blocks) == 7
    slabs, language, material, idioms, metal_dirt, model, asset = blocks
    assert compile_recipe(slabs, "slabs.pat", require_material=True).ok
    for text in (language + material, language + material.split("material(")[0] + idioms, metal_dirt):
        r = compile_recipe(text)
        assert r.ok, [(d.code, d.message) for d in r.diagnostics]
    # the asset example: a whole .asset, its triplanar path relative to the test assets
    from patina.lang.asset import compile_asset

    r = compile_asset(model, "model.asset")
    assert not r.diagnostics and [p["name"] for p in r.model["parts"]] == ["fence", "fence"]
    r = compile_asset(asset, str(Path(__file__).parent / "recipes_assets" / "guide.asset"))
    assert not r.diagnostics and not r.texture_diagnostics, \
        [(d.code, d.message) for d in r.diagnostics + r.texture_diagnostics]


def test_guide_lists_codes_that_exist():
    from patina.core.diagnostics import CODES

    for code in re.findall(r"^\| ([EW]\d{3}) \|", cli.guide_text("checks") + cli.guide_text("mesh"), re.M):
        assert code in CODES, code


# --------------------------------------------------------------------------- nodes and presets


def test_list_nodes():
    text = texts(call("list_nodes"))[0]
    assert text == cli.nodes_text()
    assert "perlin" in text and "levels" in text
    noise = texts(call("list_nodes", category="noise"))[0]
    assert re.search(r"^perlin ", noise, re.M) and not re.search(r"^levels ", noise, re.M)


def test_list_nodes_bad_category():
    res = call("list_nodes", category="nope")
    d = answer_json(res)
    assert d["ok"] is False and d["diagnostics"][0]["code"] == "E201"
    assert "noise" in d["diagnostics"][0]["hint"]


def test_describe_node():
    res = call("describe_node", names=["levels", "fbm"])
    text = texts(res)[0]
    sigs, errs = cli.describe_sigs(["levels", "fbm"])
    assert text == "\n\n".join(cli.describe_text(s) for s in sigs)
    assert not images(res)


def test_describe_node_unknown_and_thumbnail():
    res = call("describe_node", names=["levles"])
    assert "E201" in texts(res)[0] and "levels" in texts(res)[0]
    res = call("describe_node", names=["perlin"], thumbnails=True)
    imgs = images(res)
    assert len(imgs) == 1 and decode(imgs[0]).size == (128, 128)


def test_presets():
    d = json.loads(texts(call("list_presets"))[0])
    names = {p["name"]: p for p in d["presets"]}
    assert "scaling_rust" in names and names["scaling_rust"]["description"]
    assert Path(names["scaling_rust"]["path"]).is_file()
    text = texts(call("get_preset", name="scaling_rust"))[0]
    assert text == PRESET.read_text(encoding="utf-8")
    bad = answer_json(call("get_preset", name="scaling_rst"))
    assert bad["ok"] is False and bad["diagnostics"][0]["code"] == "E201"
    assert "scaling_rust" in bad["diagnostics"][0]["hint"]


# --------------------------------------------------------------------------- check


def test_check_path_and_text(out_dir):
    d = answer_json(call("check", recipe=str(PRESET)))
    assert d["ok"] and d["ir_hash"] and d["nodes"] > 10
    assert d["recipe_path"] == str(PRESET)
    t = answer_json(call("check", recipe=PRESET.read_text(encoding="utf-8")))
    assert t["ok"] and t["ir_hash"] == d["ir_hash"]
    p = Path(t["recipe_path"])
    assert p.is_file() and p.parent == out_dir / "recipes"


@pytest.mark.parametrize("name", ["e202_unknown_parameter", "e217_endless_while", "e206_seed_fraction",
                                  "e201_unknown_node", "e100_unclosed_paren", "e208_mask_of_missing_layer"])
def test_check_bad_recipes_give_the_cli_diagnostics(name):
    path = BAD / f"{name}.pat"
    ok, cli_diags, _, _ = cli.check_recipe(str(path))
    assert not ok
    expected = [d.code for d in sorted(cli_diags, key=lambda d: (d.span or (0,), d.code))]
    assert name[:4].upper() in expected
    for recipe in (str(path), path.read_text(encoding="utf-8")):
        res = call("check", recipe=recipe)
        assert not res.isError
        assert_no_traceback(res)
        d = answer_json(res)
        assert d["ok"] is False
        assert sorted(x["code"] for x in d["diagnostics"]) == sorted(expected)
        assert d["text"]


def test_check_missing_file_and_empty():
    d = answer_json(call("check", recipe="/nonexistent/folder/x.pat"))
    assert d["diagnostics"][0]["code"] == "E601"
    d = answer_json(call("check", recipe="   "))
    assert d["ok"] is False and d["diagnostics"][0]["code"] == "E209"


def test_text_or_path():
    assert M.is_recipe_text("x = perlin()")
    assert M.is_recipe_text("a = 1\nb = 2")
    assert not M.is_recipe_text("some/where/recipe.pat")
    assert not M.is_recipe_text(str(PRESET))
    assert not M.is_recipe_text("graph.json")


# --------------------------------------------------------------------------- render


def test_render_sheet(out_dir):
    res = call("render", recipe=SMALL, size=128)
    assert not res.isError and res.structuredContent is None
    imgs = images(res)
    assert len(imgs) == 1
    readout = texts(res)[0]
    assert "Channels" in readout and "Layer coverage" in readout
    head = answer_json(res)
    info = head["image"]
    disk = Path(info["path"])
    assert disk.is_file() and disk.parent == out_dir / "renders"
    with Image.open(disk) as im:
        assert list(im.size) == info["size"] and im.size[0] == 1536
    sent = decode(imgs[0])
    assert max(sent.size) <= M.MAX_EDGE
    assert len(base64.b64decode(imgs[0].data)) <= M.MAX_BYTES
    assert imgs[0].mimeType in ("image/png", "image/jpeg")
    # the base64 is not repeated in any text block
    assert all(imgs[0].data[:200] not in t for t in texts(res))


def test_render_wide_sheet_is_scaled_down_for_the_client():
    res = call("render", recipe=SMALL, size=64, width=4096)
    info = answer_json(res)["image"]
    assert info["size"][0] == 4096
    sent = decode(images(res)[0])
    assert max(sent.size) == M.MAX_EDGE and list(sent.size) == info["sent_size"]
    assert len(base64.b64decode(images(res)[0].data)) <= M.MAX_BYTES


def test_render_one_channel():
    res = call("render", recipe=SMALL, view="roughness", size=128)
    imgs = images(res)
    assert len(imgs) == 1 and decode(imgs[0]).size == (128, 128)
    assert "roughness" in texts(res)[0] and "mean" in texts(res)[0]
    res = call("render", recipe=SMALL, view="layer:paint.alpha", size=64)
    assert len(images(res)) == 1 and answer_json(res)["ok"]


def test_render_against():
    other = SMALL.replace('"#2f5d3a"', '"#8a3a2a"')
    res = call("render", recipe=SMALL, against=other, size=64)
    assert len(images(res)) == 1
    head = answer_json(res)
    assert head["image"]["path"].endswith(".ab.png")
    res = call("render", recipe=SMALL, view="albedo", against=other, size=64)
    assert answer_json(res)["diagnostics"][0]["code"] == "E213"


def test_render_bad_recipe_gives_diagnostics_and_no_image():
    res = call("render", recipe=str(BAD / "e202_unknown_parameter.pat"), size=64)
    assert not images(res)
    assert_no_traceback(res)
    d = answer_json(res)
    assert d["ok"] is False and {x["code"] for x in d["diagnostics"]} == {"E202"}
    res = call("render", recipe=SMALL, view="nothing_here", size=64)
    assert answer_json(res)["diagnostics"][0]["code"] == "E201"


@pytest.mark.parametrize("size", [100, 8, 8192, 0])
def test_render_bad_size(size):
    d = answer_json(call("render", recipe=SMALL, size=size))
    assert d["ok"] is False and d["diagnostics"][0]["code"] == "E205"


def test_render_bad_width():
    d = answer_json(call("render", recipe=SMALL, size=64, width=100))
    assert d["diagnostics"][0]["code"] == "E205"


# --------------------------------------------------------------------------- inspect


def test_inspect():
    res = call("inspect", recipe=SMALL, targets=["grain", "layer:paint.mask", "albedo"], size=64)
    imgs = images(res)
    assert len(imgs) == 3
    head = answer_json(res)
    assert [i["name"] for i in head["items"]] == ["grain", "layer:paint.mask", "albedo"]
    for it, img in zip(head["items"], imgs):
        assert Path(it["image"]["path"]).is_file()
        assert decode(img).size == (64, 64)
    assert "p50" in texts(res)[0]


def test_inspect_errors():
    d = answer_json(call("inspect", recipe=SMALL, targets=["nope"], size=64))
    assert d["diagnostics"][0]["code"] == "E201"
    d = answer_json(call("inspect", recipe=SMALL, targets=[f"t{i}" for i in range(9)], size=64))
    assert d["diagnostics"][0]["code"] == "E213"
    d = answer_json(call("inspect", recipe=SMALL, targets=[], size=64))
    assert d["diagnostics"][0]["code"] == "E203"
    d = answer_json(call("inspect", recipe=SMALL, targets=["layer:pain.mask"], size=64))
    assert d["diagnostics"][0]["code"] == "E201"


# --------------------------------------------------------------------------- export


def test_export_not_available(monkeypatch, out_dir):
    monkeypatch.setitem(sys.modules, "patina.export", None)  # import fails as in a build without it
    res = call("export", recipe=SMALL, out_dir=str(out_dir / "exp"))
    assert_no_traceback(res)
    d = answer_json(res)
    assert d["ok"] is False and d["diagnostics"][0]["code"] == "E609"
    assert "not available in this build" in d["diagnostics"][0]["message"]
    assert not (out_dir / "exp").exists()


def _fake_export(monkeypatch, fn, error_cls=None):
    mod = types.ModuleType("patina.export")
    mod.export_material = fn
    mod.ExportError = error_cls or type("ExportError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "patina.export", mod)
    import patina
    monkeypatch.setattr(patina, "export", mod, raising=False)   # `import patina.export as ex` reads this
    return mod


def test_export_calls_export_material(monkeypatch, out_dir):
    seen = {}

    class F:
        def __init__(self, path, n, kind, channel):
            self.path, self.bytes, self.kind, self.channel = path, n, kind, channel

    def export_material(recipe, out, size=2048, profile="png", key=None, normal=None, **kw):
        seen.update(recipe=recipe, out=out, size=size, profile=profile, key=key, normal=normal)
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "export.json").write_text(json.dumps({"warnings": [
            {"code": "W610", "message": "displace_in is above 0.2"}]}))
        return [F(Path(out) / "m_albedo.png", 123, "png", "albedo")]

    _fake_export(monkeypatch, export_material)
    d = answer_json(call("export", recipe=SMALL, out_dir=str(out_dir / "exp"), size=256, profile="remix",
                         key="6A9474D3CF7EFDE1"))
    assert d["ok"] is True
    assert seen["size"] == 256 and seen["profile"] == "remix" and seen["key"] == "6A9474D3CF7EFDE1"
    assert Path(seen["recipe"]).is_file()  # recipe text arrives as a saved .pat
    assert d["files"] == [{"path": str(out_dir / "exp" / "m_albedo.png"), "bytes": 123, "kind": "png",
                           "channel": "albedo"}]
    assert d["diagnostics"][0]["code"] == "W610"


def test_export_errors_are_diagnostics(monkeypatch, out_dir):
    class ExportError(Exception):
        def __init__(self, code, message, hint=None, data=None):
            super().__init__(f"{code}: {message}")
            self.code, self.message, self.hint, self.data = code, message, hint, data or {}

    def bad_args(*a, **k):
        raise ExportError("E603", "size 100 is not a power of two", "use 1024, 2048 or 4096")

    _fake_export(monkeypatch, bad_args, ExportError)
    d = answer_json(call("export", recipe=SMALL, out_dir=str(out_dir / "e")))
    assert d["diagnostics"][0]["code"] == "E603" and d["diagnostics"][0]["hint"]

    def recipe_error(*a, **k):
        cli.load(str(BAD / "e202_unknown_parameter.pat"))

    _fake_export(monkeypatch, recipe_error, ExportError)
    d = answer_json(call("export", recipe=SMALL, out_dir=str(out_dir / "e")))
    assert {x["code"] for x in d["diagnostics"]} == {"E202"}


# --------------------------------------------------------------------------- errors, lock, state


def test_internal_error_is_e506_without_traceback(monkeypatch):
    def boom(path):
        raise ValueError("kaboom")

    monkeypatch.setattr(cli, "check_recipe", boom)
    res = call("check", recipe=SMALL)
    assert not res.isError
    assert_no_traceback(res)
    d = answer_json(res)
    assert d["diagnostics"][0]["code"] == "E506" and "kaboom" in d["diagnostics"][0]["message"]


def test_renders_are_serialised(monkeypatch, out_dir):
    """Two renders at once: they run one after the other, and the second waits instead of failing."""
    active, peak = [0], [0]
    guard = threading.Lock()

    def slow_sheet(a, out=None):
        with guard:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.4)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), (10, 20, 30)).save(out)
        with guard:
            active[0] -= 1
        return types.SimpleNamespace(text="fake readout"), out, {"diagnostics": []}

    monkeypatch.setattr(cli, "make_sheet", slow_sheet)
    results = []

    async def go():
        async with create_connected_server_and_client_session(M.build_server()._mcp_server) as s:
            async def one(i):
                results.append(await s.call_tool("render", {"recipe": SMALL + f"# {i}\n", "size": 64}))

            async with anyio.create_task_group() as tg:
                for i in range(3):
                    tg.start_soon(one, i)

    t0 = time.perf_counter()
    anyio.run(go)
    assert time.perf_counter() - t0 >= 1.1  # 3 x 0.4 s, not in parallel
    assert peak[0] == 1
    assert len(results) == 3 and all(len(images(r)) == 1 for r in results)
    waits = sorted(answer_json(r)["queued_ms"] for r in results)
    assert waits[-1] > 300


def test_stateless(out_dir):
    """Nothing carries over between calls: the answer depends only on the arguments."""
    a1 = answer_json(call("render", recipe=SMALL, size=64))
    b = answer_json(call("render", recipe=SMALL.replace("seed=1", "seed=5"), size=64))
    a2 = answer_json(call("render", recipe=SMALL, size=64))
    assert a1["image"]["path"] == a2["image"]["path"] != b["image"]["path"]
    # a path is read again on every call
    p = out_dir / "edit_me.pat"
    p.write_text(SMALL, encoding="utf-8")
    assert answer_json(call("check", recipe=str(p)))["ok"]
    p.write_text(SMALL.replace("levels(0.3, 0.7)", "levels(low=0.3)"), encoding="utf-8")
    d = answer_json(call("check", recipe=str(p)))
    assert d["ok"] is False and d["diagnostics"][0]["code"] == "E202"
    p.write_text(SMALL, encoding="utf-8")
    assert answer_json(call("check", recipe=str(p)))["ok"]


# --------------------------------------------------------------------------- images


def test_encode_image_png_when_small():
    im = Image.new("RGB", (800, 600), (40, 80, 120))
    data, mime, size = M.encode_image(im)
    assert mime == "image/png" and size == (800, 600) and len(data) <= M.MAX_BYTES


def test_encode_image_jpeg_fallback_and_limits():
    import numpy as np

    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 256, (3000, 4000, 3), dtype=np.uint8), "RGB")
    data, mime, size = M.encode_image(im)
    assert mime == "image/jpeg" and max(size) == M.MAX_EDGE and len(data) <= M.MAX_BYTES
    assert Image.open(io.BytesIO(data)).size == size


# --------------------------------------------------------------------------- the real stdio server


def test_stdio_smoke(out_dir):
    """bench/mcp_smoke.py: the installed `patina-mcp` over stdio, like a client."""
    exe = Path(sys.executable).parent / "patina-mcp"
    if not exe.is_file():
        pytest.skip("patina-mcp entry point not installed (uv sync)")
    r = subprocess.run([sys.executable, str(REPO / "bench" / "mcp_smoke.py"), "--size", "64",
                        "--out", str(out_dir / "smoke")],
                       capture_output=True, text=True, timeout=300,
                       env={**os.environ, "PYTHONPATH": str(REPO)})          # the server of this folder, not the one that is installed
    assert r.returncode == 0, r.stdout + r.stderr
    assert "smoke test passed" in r.stdout


def test_describe_node_height_mode():
    text = texts(call("describe_node", names=["height_max", "add"]))[0]
    assert "raw stack height units" in text and "add  (math" in text and "add(thickness=1)" in text


def test_stats_tool_numbers_only():
    res = call("stats", recipe=SMALL, targets=["roughness"], size=32, above=[0.5])
    assert not images(res)
    d = json.loads(texts(res)[0])
    assert d["ok"] and d["items"][0]["components"][""]["above"].keys() == {"0.5"}
    assert d["layers"] and "no image written" in d["text"]


def test_render_one_to_one_writes_a_1to1_png():
    res = call("render", recipe=SMALL, size=128, one_to_one=True)
    head = json.loads(texts(res)[0].rsplit("\n\n", 1)[1])
    assert Image.open(head["image"]["path"]).size[0] == 4 * 128 + 40
