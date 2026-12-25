"""Call one tool of the patina MCP server from a shell, through the real MCP protocol over stdio.

For agents and tests that cannot attach the server as an MCP client themselves: every call starts
`patina-mcp`, sends one `tools/call`, prints the text answer and saves returned images as PNGs.

    PATINA_DEVICE=cpu .venv/bin/python scripts/mcp_call.py --list                 # tools and their inputs
    ... scripts/mcp_call.py guide '{}'
    ... scripts/mcp_call.py build_mesh '{"recipe": "/abs/path/prop.asset"}' --out /abs/folder
    ... scripts/mcp_call.py asset_sheet @args.json --out /abs/folder              # arguments from a file

Images go to --out (default: the current folder) as <tool>_<n>.png (the next free number, so
earlier images are kept); their paths are printed. The
server's own outputs (renders, exports) go to PATINA_MCP_OUT, which is set to --out as well.
Exit 1 when the tool answers with isError.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shlex
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def default_server() -> str:
    exe = Path(sys.executable).parent / "patina-mcp"
    return str(exe) if exe.exists() else f"{sys.executable} -m patina.mcp_server"


async def run(a) -> int:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cmd = shlex.split(a.server)
    env = dict(os.environ)
    env.setdefault("PATINA_DEVICE", "cpu")
    env["PATINA_MCP_OUT"] = str(out)
    params = StdioServerParameters(command=cmd[0], args=cmd[1:], env=env, cwd=str(REPO))
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        if a.list:
            for t in (await s.list_tools()).tools:
                print(f"## {t.name}\n{(t.description or '').strip()}\ninput: {json.dumps(t.inputSchema)}\n")
            return 0
        raw = a.args or "{}"
        if raw.startswith("@"):
            raw = Path(raw[1:]).read_text(encoding="utf-8")
        res = await s.call_tool(a.tool, json.loads(raw))
        n = 0
        for c in res.content:
            if c.type == "text":
                print(c.text)
            elif c.type == "image":
                n += 1
                p = out / f"{a.tool}_{n}.png"
                while p.exists():                       # never overwrite an earlier call's image
                    n += 1
                    p = out / f"{a.tool}_{n}.png"
                p.write_bytes(base64.b64decode(c.data))
                print(f"[image saved: {p}]")
        return 1 if res.isError else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tool", nargs="?", help="tool name")
    ap.add_argument("args", nargs="?", help="JSON arguments, or @file.json")
    ap.add_argument("--list", action="store_true", help="list the tools and their input schemas")
    ap.add_argument("--out", default=".", help="folder for returned images and server outputs")
    ap.add_argument("--server", default=default_server(), help="server command (default: patina-mcp)")
    a = ap.parse_args()
    if not a.list and not a.tool:
        ap.error("give a tool name or --list")
    return asyncio.run(run(a))


if __name__ == "__main__":
    sys.exit(main())
