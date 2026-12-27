"""Generate the node reference (docs/nodes.md) and its thumbnails (docs/nodes/img/*.png) from the registry.

    PATINA_DEVICE=cpu python -m patina.docs_gen            # markdown and every thumbnail
    python -m patina.docs_gen --no-images                  # markdown only (no GPU needed)
    python -m patina.docs_gen --check                      # exit 1 if docs/nodes.md is stale

The text comes from the same signatures as `patina nodes` / `patina describe` (patina.cli.describe_text),
so it always matches the registry. Thumbnails are 128 px renders of each node with default parameters,
on lavapipe (PATINA_DEVICE=cpu) so they are the same on every machine. Nodes that need inputs get standard
inputs (THUMB_INPUTS); the recipe used is shown under each picture. tests/test_docs_gen.py fails when
docs/nodes.md does not match the registry or a picture it links is missing.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DOC = REPO / "docs" / "nodes.md"
IMG_DIR = REPO / "docs" / "nodes" / "img"
THUMB = 128

# Categories without a picture: material constructs are bundles, not fields.
NO_THUMB_CATEGORIES = {"stack"}

# Standard inputs for thumbnails, by input type; the n-th input of a node gets seed n + 1.
GRAY = "fbm(freq=3, seed={seed}).levels(0.3, 0.7)"
MASK = 'shape(shape="star", size=(0.6, 0.6), softness=0.01).mask'
POSITION = "prop.position"   # 3D nodes: a 1 m plane, tilted 30 degrees, as an atlas (_render_position_thumb)
NORMAL = "prop.normal_ws"    # ... and that plane's normal
COLOR = 'ramp(fbm(freq=3, seed={seed}).levels(0.3, 0.7), ["#3b1d10", "#b5651d", "#e8d6a0"])'
ID_GRAY = "worley(scale=6, seed={seed}).id"
ID_GRID = "tiles(count=(4, 4), seed={seed}).id"   # an Id-only input (pick_cells)
VEC2 = "vec2(fbm(freq=3, seed={seed}).levels(0.3, 0.7), fbm(freq=3, seed={seed2}).levels(0.3, 0.7))"

# Parameters for nodes whose defaults render as one flat black square.
THUMB_PARAMS = {"const_gray": "value=0.6", "const_color": 'value="#b5651d"',
                "pick_cells": "cells=[(1, 1)], count=3, seed=2"}
# The same for 3D nodes (_render_position_thumb): IR params; THUMB_PARAMS holds the text shown.
THUMB_PARAMS_3D = {"scratches3d": {"density": 100.0, "length": [0.1, 0.4], "width": 0.006,
                                   "bundle_width": 0.03}}
THUMB_PARAMS |= {"aggregate": "size=0.14, smallest=0.03, large=0.7, proud=0.6",
                 "masonry": "count=(3, 6), gap=0.02",
                 "palette": 'colors=[(0, "#625f5c"), (0.35, "#8d8069"), (0.6, "#6d4a3a"), (0.85, "#a39a86")], size=0.3, grain=0.012, speckle=0.4',
                 "rocks": "size=0.12, smallest=0.01, large=0.5",
                 "plants": 'habit="creeper", count=7, size=0.2, leaf=0.03, fullness=0.6',
                 "recess": 'positions=[(0.27, 0.5), (0.73, 0.5)], size=(0.26, 0.6), shape="arch", reveal=0.02, surround=0.06, sill=0.05, stones=0.1',
                 "weld_seam": "start=(0.15, 0.3), end=(0.85, 0.7), width=0.1, ripple_spacing=0.04"}
THUMB_PARAMS["scratches3d"] = "density=100, length=(0.1, 0.4), width=0.006, bundle_width=0.03"
# Nodes whose inputs belong together: noise in their place would show nothing.
_BOARDS = "planks(count=(1, 4), joints=False)"
_STONES = 'stone_faces(id=masonry(style="rubble", count=(3, 4)).id, size=0.13, joint=0.03)'
THUMB_RECIPES = {"stone_faces": f"x = {_STONES}",
                 "bricks": "x = bricks(count=(3, 8), joint=0.018, variety=0.8, chips=0.4)",
                 "brick_faces": 'x = brick_faces(id=tiles(count=(2, 5), row_offset=0.5, gap=0).id, size=0.17, joint=0.025)',
                 "fill_joints": f"x = fill_joints({_STONES}.height, id={_STONES}.id, size=0.13)",
                 "cast_concrete": "x = cast_concrete(size=0.04, tie_size=0.1, repeat=(2, 2)).height",
                 "water_stains": "x = water_stains(length=0.6, width=0.15)",
                 "wood_grain": f"x = wood_grain(uv={_BOARDS}.uv, id={_BOARDS}.id)",
                 "fine_detail": f"x = fine_detail(id={_BOARDS}.id, size=0.2, vary=1)",
                 "peel_off": "x = peel_off(planks(count=(1, 4), joints=False).height, id=planks(count=(1, 4), joints=False).id, size=0.08)",
                 "crack_open": 'x = crack_open(fractures(mode="network", scale=2, width=0.008, branches=0, rough=0).depth, width=0.02, crumb=0.03, reach=0.25).height',
                 "rub_off": "x = rub_off(aggregate(size=0.14, smallest=0.03).height, id=aggregate(size=0.14, smallest=0.03).id, amount=0.4, size=0.1, patch=0.5)",
                 "weather": "x = weather(masonry(count=(3, 6)).height, scale=0.02)",
                 "mix_id": "x = tile_random(mix_id(tiles(count=(3, 6), row_offset=0.5).id, hex(count=(6, 6)).id, "
                           "recess(size=(0.5, 0.5), shape=\"round\").mask)).value"}

CATEGORY_ORDER = ["noise", "pattern", "shape", "tone", "colour", "math", "filter", "height", "distance", "id",
                  "scan", "stack"]

# scan(...) reads a scan set from disk: its picture is made from a small made-up set
# (patina.tex.scan.write_synthetic_scan), never from the user's licensed scans.
SCAN_THUMB_SET = "Synthetic_Bricks"
SCAN_THUMB = f'x = scan("{SCAN_THUMB_SET}").albedo   # a made-up test set, not a real scan'


def _sigs():
    from patina import cli

    avail, pending = cli.node_sigs(None)
    return avail, pending


def _members(t: str) -> list[str]:
    from patina.lang.sig import type_members

    try:
        return type_members(t)
    except Exception:  # noqa: BLE001 - an unknown spelling: treat as its own name
        return [t]


def thumb_recipe(s) -> str | None:
    """A one-node recipe that shows s with default parameters, or None when s has no picture."""
    if s.category in NO_THUMB_CATEGORIES or not s.available:
        return None
    if s.name == "scan":
        return SCAN_THUMB
    if s.name in THUMB_RECIPES:
        return THUMB_RECIPES[s.name]
    args = []
    ins = list(s.inputs.items() if hasattr(s.inputs, "items") else s.inputs)
    for i, (name, t) in enumerate(ins):
        m = _members(str(t))
        seed = i + 1
        if name in ("mask",) and "Gray" in m:
            args.append(MASK)
        elif name == "id" and "Gray" in m:
            args.append(ID_GRAY.format(seed=seed))
        elif name == "id" and "Id" in m:
            args.append(ID_GRID.format(seed=seed))
        elif "Gray" in m:
            args.append(GRAY.format(seed=seed))
        elif "Color" in m:
            args.append(COLOR.format(seed=seed))
        elif "Vec3" in m and (name == "position" or len(ins) == 1):     # a position, or a Vec3-only node
            args.append(POSITION)
        elif "Vec3" in m and name == "normal":
            args.append(NORMAL)
        elif "Vec2" in m:
            args.append(VEC2.format(seed=seed, seed2=seed + 10))
        else:
            return None
    if s.name in THUMB_PARAMS:
        args.append(THUMB_PARAMS[s.name])
    return f"x = {s.name}({', '.join(args)})"


def render_thumb(s, path: Path) -> bool:
    """Render s's thumbnail to path. False when the node cannot be shown that way."""
    import numpy as np

    from patina import cli
    from patina.lang import compile_recipe

    text = thumb_recipe(s)
    if text is None:
        return False
    if POSITION in text:
        return _render_position_thumb(s, path)
    if s.name == "scan":
        return _render_scan_thumb(text, path)
    res = compile_recipe(text + "\n", f"<thumbnail {s.name}>")
    if not res.ok:
        raise RuntimeError(f"thumbnail recipe for {s.name} does not compile: "
                           + "; ".join(f"{d.code} {d.message}" for d in res.diagnostics))
    doc = res.ir
    ref = cli.resolve(doc, "x")
    ev = cli._evaluate(doc, [ref], THUMB, False)
    arr = ev.fields[ref]
    ftype = ev.types.get(ref) or cli._field_type(doc, ref)
    if arr.dtype.kind == "f" and (arr.ndim == 2 or ftype == "Gray"):
        lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
        if lo < 0 or hi > 1:  # signed distances, unclamped results: stretch to show the shape
            arr = (arr - lo) / max(hi - lo, 1e-9)
    path.parent.mkdir(parents=True, exist_ok=True)
    cli.to_image(arr, ftype).save(path, format="PNG", optimize=True)
    return True


def _render_scan_thumb(text: str, path: Path) -> bool:
    """scan(...): a made-up set written to a temporary scan root, rendered like any thumbnail."""
    import tempfile

    from patina import cli
    from patina.lang import compile_recipe
    from patina.tex import scan as scanmod

    old = os.environ.get(scanmod.ROOT_ENV)
    with tempfile.TemporaryDirectory(prefix="patina-scan-thumb-") as tmp:
        scanmod.write_synthetic_scan(Path(tmp) / SCAN_THUMB_SET, size=256)
        os.environ[scanmod.ROOT_ENV] = tmp
        try:
            res = compile_recipe(text + "\n", "<thumbnail scan>")
            if not res.ok:
                raise RuntimeError("thumbnail recipe for scan does not compile: "
                                   + "; ".join(f"{d.code} {d.message}" for d in res.diagnostics))
            ref = cli.resolve(res.ir, "x")
            ev = cli._evaluate(res.ir, [ref], THUMB, False)
        finally:
            if old is None:
                os.environ.pop(scanmod.ROOT_ENV, None)
            else:
                os.environ[scanmod.ROOT_ENV] = old
    path.parent.mkdir(parents=True, exist_ok=True)
    cli.to_image(ev.fields[ref], "Color").save(path, format="PNG", optimize=True)
    return True


def _render_position_thumb(s, path: Path) -> bool:
    """3D nodes of a position (fbm3d, worley3d) and nodes of one Vec3 (split_vec3): a 1 m plane tilted
    30 degrees over the picture, rendered as an atlas material with one island. A
    normal input (scratches3d) gets the plane's normal."""
    import numpy as np

    from patina import cli
    from patina.core.evaluator import evaluate
    from patina.tex.atlas import AtlasContext

    ins = list(s.inputs.items() if hasattr(s.inputs, "items") else s.inputs)
    port = next(name for name, t in ins if "Vec3" in _members(str(t)) and name != "normal")
    n = THUMB
    u = (np.arange(n) + 0.5) / n
    U, V = np.meshgrid(u, u)
    pos = np.zeros((n, n, 4), np.float32)
    pos[..., 0], pos[..., 1], pos[..., 2] = U, V * np.cos(0.5236), V * np.sin(0.5236)
    ctx = AtlasContext(texel_density=float(n), coverage=np.ones((n, n), np.float32),
                       island_id=np.ones((n, n), np.uint32))
    nodes = [{"id": "p", "type": "__feed__"},
             {"id": "x", "type": s.name, "params": dict(THUMB_PARAMS_3D.get(s.name, {})),
              "inputs": {port: "p.out"}}]
    feeds = {"p": {"out": (pos, "Vec3")}}
    if any(name == "normal" for name, _ in ins):
        nrm = np.zeros((n, n, 4), np.float32)
        nrm[..., 1], nrm[..., 2] = -np.sin(0.5236), np.cos(0.5236)
        nodes.insert(1, {"id": "nrm", "type": "__feed__"})
        nodes[-1]["inputs"]["normal"] = "nrm.out"
        feeds["nrm"] = {"out": (nrm, "Vec3")}
    doc = {"patina_ir": 1, "wrap": False, "seed": 0, "nodes": nodes, "outputs": {"x": "x"}}
    arr = evaluate(doc, size=(n, n), feeds=feeds, atlas=ctx).fields["x"]
    path.parent.mkdir(parents=True, exist_ok=True)
    cli.to_image(arr, "Gray").save(path, format="PNG", optimize=True)
    return True


def _cat_key(s):
    c = s.category
    return (CATEGORY_ORDER.index(c) if c in CATEGORY_ORDER else len(CATEGORY_ORDER), c, s.name)


def markdown() -> str:
    """docs/nodes.md for the current registry. Needs no GPU."""
    from patina import cli

    avail, pending = _sigs()
    avail = sorted(avail, key=_cat_key)
    out = [
        "# Node reference",
        "",
        "Generated from the node registry by `python -m patina.docs_gen`. Do not edit by hand;",
        "`tests/test_docs_gen.py` fails when this page is out of date.",
        "",
        "Every picture is the node at 128 px with its default parameters (lavapipe). Nodes that take",
        "inputs get standard ones (the recipe line under the picture). Gray shows 0..1 as black..white",
        "(stretched to its own range when it leaves 0..1); Color is sRGB; ids are a colour per id.",
        "",
        "The same text is printed by `patina describe NAME` and the MCP tool `describe_node`.",
        "",
        "| Node | Category | What it does |",
        "|---|---|---|",
    ]
    for s in avail:
        out.append(f"| [`{s.name}`](#{s.name}) | {s.category} | {cli._first_line(s.doc).replace('|', '\\|')} |")
    out.append("")
    cat = None
    for s in avail:
        if s.category != cat:
            cat = s.category
            out += [f"## {cat}", ""]
        out += [f"### {s.name}", ""]
        recipe = thumb_recipe(s)
        if recipe is not None:
            out += [f"![{s.name}](nodes/img/{s.name}.png)", "", f"`{recipe}`", ""]
        out += ["```", cli.describe_text(s), "```", ""]
    if pending:
        out += ["## Not available in this version yet", "", "| Node | Category | Arrives in |", "|---|---|---|"]
        for s in sorted(pending, key=lambda s: s.name):
            out.append(f"| `{s.name}` | {s.category} | {s.phase} |")
        out.append("")
    out += reserved_names_section(avail, pending)
    return "\n".join(out)


def reserved_names_section(avail, pending) -> list[str]:
    """The names a recipe cannot assign to (E105, E104)."""
    from patina.lang.interp import FIXED_NAMES
    from patina.lang.parser import RESERVED_NAMES

    return ["## Names a recipe cannot assign", "",
            "Words of the language are E105: " + ", ".join(f"`{n}`" for n in sorted(FIXED_NAMES)) + ".",
            "Names of nodes are free (`erode = fbm(...)`; `x.erode(...)` still calls the node), but inside a `@pixel` function a value of",
            "the recipe hides the built-in word of the same name (`noise`, `box`, `tall`).", "",
            "Python built-ins that could run code are E104 (reserved): "
            + ", ".join(f"`{n}`" for n in sorted(RESERVED_NAMES)) + ", and every name starting with `__`.",
            "", "`seed` is the recipe seed (a whole number at the top level only). Height modes (`add`, "
            "`subtract`, `height_max`, `height_min`, `height_blend`, `replace`, `keep`) can be named "
            "values (`flush = replace(level=0.5, scale=0)`).", ""]


def linked_images(md: str) -> list[str]:
    import re

    return re.findall(r"\]\(nodes/img/([^)]+\.png)\)", md)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m patina.docs_gen", allow_abbrev=False, description=__doc__.split("\n")[0])
    p.add_argument("--no-images", action="store_true", help="write the markdown only")
    p.add_argument("--check", action="store_true", help="exit 1 if docs/nodes.md or a picture is missing/stale")
    p.add_argument("--only", nargs="*", help="render only these nodes' pictures")
    a = p.parse_args(argv)
    md = markdown()
    if a.check:
        stale = not DOC.is_file() or DOC.read_text(encoding="utf-8") != md
        missing = [n for n in linked_images(md) if not (IMG_DIR / n).is_file()]
        if stale:
            print(f"{DOC} is out of date: run python -m patina.docs_gen", file=sys.stderr)
        if missing:
            print("missing pictures: " + ", ".join(missing), file=sys.stderr)
        return 1 if stale or missing else 0
    DOC.write_text(md, encoding="utf-8")
    print(f"wrote {DOC}")
    if a.no_images:
        return 0
    if not os.environ.get("PATINA_DEVICE"):
        os.environ["PATINA_DEVICE"] = "cpu"  # thumbnails are made on lavapipe, the same everywhere
    avail, _ = _sigs()
    wanted = set(a.only) if a.only else None
    keep = set()
    for s in avail:
        if wanted is not None and s.name not in wanted:
            keep.add(f"{s.name}.png")
            continue
        path = IMG_DIR / f"{s.name}.png"
        if render_thumb(s, path):
            keep.add(path.name)
            print(f"  {path.relative_to(REPO)}")
    if wanted is None and IMG_DIR.is_dir():
        for old in IMG_DIR.glob("*.png"):
            if old.name not in keep:  # a node that is gone
                old.unlink()
                print(f"  removed {old.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
