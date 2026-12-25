"""Smoke test of the patina MCP server: start `patina-mcp` over stdio and drive it like a client.

    PATINA_DEVICE=cpu .venv/bin/python bench/mcp_smoke.py
    ... bench/mcp_smoke.py --require-export      # fail if export is not in this build yet
    ... bench/mcp_smoke.py --server "/path/to/patina-mcp" --size 256 --out /path/to/folder

Steps (each asserted): initialize, list the tools, read the guide, list and fetch a preset, check a good and
a bad recipe, render the sheet (image under the size limits, PNG on disk), inspect two values, export (when
the exporter is in this build; E609 is accepted otherwise unless --require-export). Prints one line per
step and "smoke test passed" at the end; exit 0 on success, 1 on a failed step.

This is the scripted check. The real one is a fresh Claude
Code session that is given only the MCP server and the skill; see docs/mcp.md, "Fresh-agent test".
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import shlex
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TOOLS = {"guide", "list_nodes", "describe_node", "list_presets", "get_preset", "check", "render", "inspect",
         "stats", "export"}

RECIPE = '''# smoke.pat: green paint over grey stone, worn on the ridges
grain = fbm(freq=4, seed=1).levels(0.3, 0.7)
stone = surface(albedo=mix("#55504a", "#7a746c", grain), roughness=0.6 + 0.2 * grain, height=grain)
paint = surface(albedo="#2f5d3a", roughness=0.45)
edges = curvature(below.height, radius=0.01, strength=30).convex
material(relief=0.012, base=stone, layers=[
    layer("paint", paint, mask=1 - edges.smoothstep(0.3, 0.5), height=add(thickness=0.04)),
])
'''
BAD = "x = fbm(freq=4).levels(low=0.2)\n"


class StepFailed(AssertionError):
    pass


def need(cond, msg):
    if not cond:
        raise StepFailed(msg)


def text_of(res) -> str:
    return "\n".join(c.text for c in res.content if c.type == "text")


def json_of(res) -> dict:
    t = next(c.text for c in res.content if c.type == "text")
    try:
        return json.loads(t)
    except ValueError:
        return json.loads(t[t.rindex("\n\n{") + 2:])


def images_of(res):
    return [c for c in res.content if c.type == "image"]


async def run(a) -> int:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from PIL import Image

    cmd = shlex.split(a.server)
    env = dict(os.environ)
    env.setdefault("PATINA_DEVICE", "cpu")
    env["PATINA_MCP_OUT"] = str(Path(a.out).resolve())
    params = StdioServerParameters(command=cmd[0], args=cmd[1:], env=env, cwd=str(REPO))
    step = "start"

    def ok(name, detail=""):
        print(f"ok   {name}" + (f": {detail}" if detail else ""), flush=True)

    try:
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                step = "initialize"
                init = await s.initialize()
                need(init.serverInfo.name == "patina", f"server name {init.serverInfo.name!r}")
                ok(step, f"{init.serverInfo.name}, protocol {init.protocolVersion}")

                step = "list tools"
                tools = (await s.list_tools()).tools
                names = {t.name for t in tools}
                need(names >= TOOLS, f"tools {sorted(names)}")
                need(all(t.outputSchema is None for t in tools), "a tool has structured output")
                ok(step, ", ".join(sorted(names)))

                step = "guide"
                g = text_of(await s.call_tool("guide", {}))
                need("## A recipe" in g and "height_max" in g, "guide text incomplete")
                ok(step, f"{len(g.splitlines())} lines")

                step = "presets"
                pre = json.loads(text_of(await s.call_tool("list_presets", {})))["presets"]
                need(any(p["name"] == "scaling_rust" for p in pre), "scaling_rust missing")
                body = text_of(await s.call_tool("get_preset", {"name": "scaling_rust"}))
                need("material(" in body, "preset text has no material")
                ok(step, ", ".join(p["name"] for p in pre))

                step = "nodes"
                nodes = text_of(await s.call_tool("list_nodes", {"category": "noise"}))
                desc = text_of(await s.call_tool("describe_node", {"names": ["fbm"]}))
                need("perlin" in nodes and "octaves" in desc, "node listing incomplete")
                ok(step)

                step = "check good"
                d = json_of(await s.call_tool("check", {"recipe": RECIPE}))
                need(d["ok"] and d.get("ir_hash"), f"check failed: {d.get('text')}")
                ok(step, f"ir {d['ir_hash'][:12]}, {d['nodes']} nodes")

                step = "check bad"
                d = json_of(await s.call_tool("check", {"recipe": BAD}))
                need(not d["ok"] and d["diagnostics"][0]["code"] == "E202", f"expected E202: {d}")
                need("Traceback" not in json.dumps(d), "traceback in the answer")
                ok(step, d["diagnostics"][0]["message"])

                step = "render sheet"
                res = await s.call_tool("render", {"recipe": RECIPE, "size": a.size})
                need(not res.isError and res.structuredContent is None, "error or structured content")
                imgs = images_of(res)
                need(len(imgs) == 1, f"{len(imgs)} images")
                raw = base64.b64decode(imgs[0].data)
                im = Image.open(io.BytesIO(raw))
                need(max(im.size) <= 1568 and len(raw) <= 1_000_000, f"image {im.size}, {len(raw)} bytes")
                info = json_of(res)["image"]
                need(Path(info["path"]).is_file(), f"no file at {info['path']}")
                ok(step, f"sent {im.size[0]}x{im.size[1]} {imgs[0].mimeType} {len(raw) // 1024} KiB, "
                         f"file {info['path']}")

                step = "render against"
                res = await s.call_tool("render", {"recipe": RECIPE, "size": a.size,
                                                   "against": RECIPE.replace("#2f5d3a", "#7a2f22")})
                need(len(images_of(res)) == 1 and json_of(res)["image"]["path"].endswith(".ab.png"), "no A/B")
                ok(step)

                step = "inspect"
                res = await s.call_tool("inspect", {"recipe": RECIPE, "targets": ["layer:paint.alpha", "grain"],
                                                    "size": a.size})
                need(len(images_of(res)) == 2, "expected two images")
                ok(step)

                step = "export"
                out = Path(a.out).resolve() / "export"
                d = json_of(await s.call_tool("export", {"recipe": RECIPE, "out_dir": str(out),
                                                         "size": max(a.size, 64), "profile": "png"}))
                if d.get("ok"):
                    files = d["files"]
                    need(files and all(Path(f["path"]).is_file() for f in files), f"export files: {files}")
                    ok(step, f"{len(files)} files in {out}")
                else:
                    code = d["diagnostics"][0]["code"]
                    need(code == "E609" and not a.require_export, f"export failed: {d.get('text')}")
                    ok(step, "not available in this build (E609), accepted")
    except StepFailed as e:
        print(f"FAIL {step}: {e}", flush=True)
        return 1
    except Exception as e:  # noqa: BLE001 - report the step that broke
        print(f"FAIL {step}: {type(e).__name__}: {e}", flush=True)
        return 1
    print("smoke test passed", flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--server", default=str(Path(sys.executable).parent / "patina-mcp"),
                   help="command that starts the server (default: patina-mcp next to this python)")
    p.add_argument("--size", type=int, default=128, help="texture size for the renders")
    p.add_argument("--out", default=str(REPO / "out" / "mcp-smoke"), help="the server's output folder")
    p.add_argument("--require-export", action="store_true", help="fail when export is not available")
    a = p.parse_args(argv)
    return asyncio.run(run(a))


if __name__ == "__main__":
    sys.exit(main())
