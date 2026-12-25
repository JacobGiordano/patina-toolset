"""The patina MCP server: stateless tools over stdio; the asset tools are in
``patina.mcp_assets``.

    patina-mcp                       # stdio; register it with an MCP client (docs/mcp.md)

Design points:
- **Stateless.** Every tool takes the recipe text itself or a path to a `.pat` / IR `.json` file.
  Recipe text is saved under ``<out>/recipes/<hash>.pat`` (the same text always gets the same file) and
  then goes through exactly the code the CLI runs (``patina.cli``: ``check_recipe``, ``make_sheet``,
  ``inspect_values``, ``nodes_text``, ``describe_text``).
- **Images** come back as MCP image content, long edge at most 1568 px, PNG when it fits in about 1 MB,
  JPEG otherwise. The full-size PNG is always written to disk and its path returned, for clients that
  cannot show tool images. Image tools are registered with structured output off, so no client copies
  the base64 into a JSON text block.
- **One render at a time.** GPU work runs in a worker thread under ``RENDER_LOCK``; a second call waits
  (it never fails because the GPU is busy). The wait is reported as ``queued_ms``.
- **Errors are diagnostics**, never tracebacks: recipe problems keep their codes (internals 8.2), a bug
  in patina is E506 with the traceback in the server log (stderr), a missing exporter is E609, a folder
  that cannot be written (read-only file system, no permission, disk full) is E601 naming the folder.

Output folder: ``$PATINA_MCP_OUT``, else ``patina-out`` in the server's working folder.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import sys
import threading
import time
import traceback
from argparse import ArgumentTypeError
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Callable

from pydantic import Field

from patina import cli
from patina.core.diagnostics import Diagnostic, format_text, fs_error_diagnostic, has_errors

log = logging.getLogger("patina.mcp")

MAX_EDGE = 1568                 # long edge of an image sent to the client
MAX_BYTES = 1_000_000           # PNG above this is sent as JPEG
MAX_TARGETS = 8                 # inspect targets per call
RENDER_LOCK = threading.Lock()
OUT_ENV = "PATINA_MCP_OUT"
REPO = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- errors


class ToolError(Exception):
    """Diagnostics to return as the tool's answer."""

    def __init__(self, diagnostics: list[Diagnostic]):
        self.diagnostics = diagnostics


def _diag_json(diags) -> list[dict]:
    return [d.to_json() if isinstance(d, Diagnostic) else d for d in diags]


def diagnostics_answer(diags, **extra) -> str:
    """The text answer for a call that produced errors: JSON with `ok`, the diagnostics and a text form."""
    ds = [d if isinstance(d, Diagnostic) else cli._diag_from_dict(d) for d in diags]
    return json.dumps({"ok": not has_errors(ds), **extra, "diagnostics": _diag_json(ds),
                       "text": format_text(ds)}, indent=2, ensure_ascii=False)


def _as_diagnostics(e: BaseException) -> list[Diagnostic] | None:
    """Known exception types -> diagnostics; None for a bug."""
    from patina.core.device import DeviceSelectionError
    from patina.core.evaluator import EvaluationError

    if isinstance(e, ToolError):
        return e.diagnostics
    if isinstance(e, cli.RecipeErrors):
        return e.diagnostics
    if isinstance(e, EvaluationError):
        return [cli._diag_from_dict(d) for d in e.diagnostics]
    if isinstance(e, DeviceSelectionError):
        return [Diagnostic("E503", str(e), "set PATINA_DEVICE to cpu, gpu or part of an adapter name "
                                           "in the server's environment")]
    if isinstance(e, OSError):
        d = fs_error_diagnostic(e)
        if d is not None:
            return [d]
    ExportError = _export_error_class()
    if ExportError is not None and isinstance(e, ExportError):
        d = getattr(e, "diagnostic", None)
        if isinstance(d, Diagnostic):
            return [d]
        return [Diagnostic(getattr(e, "code", "E603"), getattr(e, "message", str(e)), getattr(e, "hint", None),
                           data=getattr(e, "data", None) or None)]
    return None


def safe(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Run a tool body; recipe errors become a diagnostics answer, bugs become E506 (never a traceback)."""

    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - the point: nothing escapes as a traceback
            diags = _as_diagnostics(e)
            if diags is None:
                log.error("internal error in %s:\n%s", fn.__name__, traceback.format_exc())
                diags = [Diagnostic("E506", f"internal error in {fn.__name__}: {type(e).__name__}: {e}",
                                    "a bug in patina, not in the recipe; the traceback is in the server log")]
            return diagnostics_answer(diags)

    run.__name__ = fn.__name__
    run.__doc__ = fn.__doc__
    return run


# --------------------------------------------------------------------------- recipes and folders


def out_root() -> Path:
    p = Path(os.environ.get(OUT_ENV) or (Path.cwd() / "patina-out")).expanduser().resolve()
    return p


def is_recipe_text(recipe: str) -> bool:
    """Recipe text or a path? Text when it has a line break; a path when it ends in .pat/.json or names
    an existing file; anything else is text (a one-line recipe)."""
    if "\n" in recipe or "\r" in recipe:
        return True
    s = recipe.strip()
    if s.endswith((".pat", ".json")):
        return False
    try:
        return not Path(s).expanduser().is_file()
    except OSError:
        return True


def recipe_file(recipe: str) -> tuple[str, bool]:
    """Recipe text or path -> (a path the CLI functions can load, whether it was text)."""
    if not isinstance(recipe, str) or not recipe.strip():
        raise ToolError([Diagnostic("E209", "the recipe is empty",
                                    "pass the recipe text or a path to a .pat file; get_preset gives a start")])
    if not is_recipe_text(recipe):
        if recipe.strip().endswith(".asset"):
            raise ToolError([Diagnostic("E213", "this is an asset recipe (.asset)",
                                        "use the asset tools: check_asset, build_mesh, asset_sheet, render_asset, "
                                        "export_asset")])
        return str(Path(recipe.strip()).expanduser().resolve()), False
    data = recipe.encode("utf-8", "surrogatepass")
    if len(data) > 1 << 20:  # far above the compiler's own limit (E217); do not write huge files
        raise ToolError([Diagnostic("E217", f"the recipe is {len(data)} bytes", "split it into smaller recipes")])
    d = out_root() / "recipes"
    p = d / f"{hashlib.sha256(data).hexdigest()[:12]}.pat"
    if not p.is_file():
        try:
            d.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, p)
        except OSError as e:
            raise ToolError([Diagnostic("E601", f"cannot write the recipe to {p}: {e.strerror or e}",
                                        f"set {OUT_ENV} to a writable folder")]) from None
    return str(p), True


def _content_key(*parts: Any) -> str:
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, str) and part and Path(part).is_file():
            h.update(Path(part).read_bytes())
        h.update(repr(part).encode("utf-8", "surrogatepass"))
    return h.hexdigest()[:10]


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[:60] or "value"


def _size(v: int, *, lo: int = 16, hi: int = 4096, what: str = "size") -> int:
    try:
        n = cli._size(str(int(v)))
    except (ArgumentTypeError, ValueError, TypeError):
        n = None
    if n is None or n < lo or n > hi:
        raise ToolError([Diagnostic("E205", f"{what} = {v!r} is not a power of two from {lo} to {hi}",
                                    "use 256, 512 or 1024 while editing")])
    return n


# --------------------------------------------------------------------------- images


def encode_image(img, max_edge: int = MAX_EDGE, max_bytes: int = MAX_BYTES) -> tuple[bytes, str, tuple[int, int]]:
    """A PIL image -> (bytes, mime type, (w, h)) for the client: long edge <= max_edge, PNG when it is
    at most max_bytes, else JPEG at the best quality that fits."""
    from PIL import Image

    w, h = img.size
    if max(w, h) > max_edge:
        k = max_edge / max(w, h)
        img = img.resize((max(1, round(w * k)), max(1, round(h * k))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    if buf.tell() <= max_bytes:
        return buf.getvalue(), "image/png", img.size
    rgb = img.convert("RGB")
    data = b""
    for q in (90, 82, 74, 66, 58, 50, 40, 30):
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=q, optimize=True)
        data = buf.getvalue()
        if len(data) <= max_bytes:
            break
    return data, "image/jpeg", img.size


def image_content(path: Path):
    """The file at path -> (ImageContent for the client, a short description of what was sent)."""
    from mcp.types import ImageContent
    from PIL import Image

    with Image.open(path) as im:
        im.load()
        full = im.size
        data, mime, sent = encode_image(im)
    info = {"path": str(path), "size": list(full), "sent_size": list(sent), "sent_format": mime.split("/")[1],
            "sent_bytes": len(data)}
    return ImageContent(type="image", data=base64.b64encode(data).decode("ascii"), mimeType=mime), info


# --------------------------------------------------------------------------- GPU work, one at a time


def locked(fn: Callable[..., Any], *args, **kwargs):
    """Run fn under RENDER_LOCK; returns (result, ms spent waiting for the lock)."""
    t0 = time.perf_counter()
    with RENDER_LOCK:
        waited = (time.perf_counter() - t0) * 1e3
        return fn(*args, **kwargs), waited


async def in_worker(fn: Callable[..., Any], *args, **kwargs):
    """Run a blocking tool body in a worker thread so the server keeps answering (and queues renders)."""
    import anyio

    return await anyio.to_thread.run_sync(lambda: fn(*args, **kwargs))


# --------------------------------------------------------------------------- tool bodies (plain functions)


def tool_guide(topic: str | None = None) -> str:
    return cli.guide_text(topic or None)


def _command(*args: str) -> str:
    """A command of the CLI, run in this process; what it prints."""
    import contextlib

    a, said = cli.build_parser().parse_args(list(args)), io.StringIO()
    with contextlib.redirect_stdout(said):
        a.fn(a)
    return said.getvalue().strip()


def _options(options: str | None) -> list[str]:
    import shlex

    try:
        return shlex.split(options or "")
    except ValueError as e:
        raise ToolError([Diagnostic("E205", f"options: {e}", 'write them as in a shell, e.g. --rows dark --share rust="#6b3a20"')]) from None


def tool_start(name: str | None = None, original: str | None = None, folder: str | None = None, options: str | None = None, force: bool = False):
    """A finished material that takes places, colours and wear from the original (`patina start`)."""
    from mcp.types import TextContent

    if not name:
        return _command("start")
    if not original or not folder:
        raise ToolError([Diagnostic("E203", "start needs the original and a folder", "start(name='painted_steel', original='/path/original.png', folder='/path/out')")])
    out = Path(folder).expanduser().resolve()
    said, _ = locked(_command, "start", name, str(Path(original).expanduser().resolve()), "-o", str(out), *(["--force"] if force else []), *_options(options))
    img, info = image_content(out / "recipe.compare.png")
    return [TextContent(type="text", text=said + f"\nrecipe: {out / 'recipe.pat'}\npicture: {info['path']}"), img]


def tool_measure(original: str, folder: str, options: str | None = None):
    """What stands where in the original, as values for a recipe (`patina measure`)."""
    from mcp.types import TextContent

    out = Path(folder).expanduser().resolve() / "original.measured.pat"
    said, _ = locked(_command, "measure", str(Path(original).expanduser().resolve()), "-o", str(out), *_options(options))
    img, info = image_content(out.with_suffix(".png"))
    return [TextContent(type="text", text=said + f"\npicture: {info['path']}"), img]


def tool_compare(recipe: str, original: str, at: list[float] | None = None, final: bool = False, size: int = 2048):
    """A recipe beside the picture it remakes (`patina compare`)."""
    from mcp.types import TextContent

    path, was_text = recipe_file(recipe)
    x, y = (at or [0.5, 0.5])[:2] if len(at or [0, 0]) == 2 else (None, None)
    if x is None:
        raise ToolError([Diagnostic("E205", f"at={at}: give two numbers", "the middle of the cut as fractions of the picture, e.g. [0.3, 0.7]")])
    out = Path(path).with_suffix(".compare.png")
    said, _ = locked(_command, "compare", path, str(Path(original).expanduser().resolve()), "--at", f"{x},{y}", "--size", str(_size(size)), *(["--final"] if final else []))
    img, info = image_content(out)
    return [TextContent(type="text", text=said + f"\npicture: {info['path']}"), img]


def tool_look(recipe: str | None = None, about: str | None = None, only: list[str] | None = None, at: list[float] | None = None, zoom: float | None = None,
              light: str | None = None, before: bool | int | None = None, show: str | None = None, wait: float | None = None) -> list:
    """The picture of the page of `patina gui`, and what the person did there (`patina look`)."""
    from mcp.types import TextContent

    from patina.gui import look as LK

    if recipe and is_recipe_text(recipe):
        raise ToolError([Diagnostic("E205", "look takes the path of a .pat file, not the text", "the page shows files: save the recipe first, then look at it; or use render")])
    model = LK.of_model(recipe)
    if at is not None and model and len(at) != 3:
        raise ToolError([Diagnostic("E205", f"at={at}: for a model give three numbers in metres", "e.g. [0.5, 0, 1.2]")])
    if at is not None and not model and (len(at) != 2 or not all(-0.001 <= v <= 1.001 for v in at)):
        raise ToolError([Diagnostic("E205", f"at={at}: give two fractions of the tile from 0 to 1", "e.g. [0.3, 0.7]")])
    try:
        got = LK.look(Path(recipe).expanduser() if recipe else None, anywhere=True, lock=RENDER_LOCK, about=about, only=LK.check_only(list(only), model) if only else None, at=at,
                      zoom=zoom, light=LK.read_light(light), before=before, show=show, wait=wait)
        out = LK.save(got)
    except LK.CannotLook as e:
        raise ToolError([Diagnostic("E100", str(e))]) from None
    said = TextContent(type="text", text=LK.words(got, out))
    return [said, image_content(out)[0]] if out else [said]


def tool_list_nodes(category: str | None = None) -> str:
    text = cli.nodes_text(category or None)
    if not text.strip():
        avail, pending = cli.node_sigs(None)
        cats = sorted({s.category for s in avail + pending})
        raise ToolError([Diagnostic("E201", f"no nodes in category '{category}'",
                                    "categories: " + ", ".join(cats), data={"categories": cats})])
    return text


def node_thumbnail(name: str) -> Path | None:
    p = REPO / "docs" / "nodes" / "img" / f"{name}.png"
    return p if p.is_file() else None


def tool_describe_node(names: list[str], thumbnails: bool = False):
    if isinstance(names, str):
        names = [names]
    if not names:
        raise ToolError([Diagnostic("E203", "no node names given", "for example describe_node(['fbm', 'levels'])")])
    texts, _, errors = cli.describe_entries(list(names))
    found, _ = cli.describe_sigs(list(names))
    parts: list[Any] = ["\n\n".join(texts)]
    if errors:
        parts[0] = (parts[0] + "\n\n" if texts else "") + format_text(errors)
    if thumbnails:
        from mcp.types import TextContent

        parts = [TextContent(type="text", text=parts[0])]
        for s in found:
            p = node_thumbnail(s.name)
            if p is not None:
                img, info = image_content(p)
                parts += [TextContent(type="text", text=f"{s.name} with default parameters: {info['path']}"), img]
    return parts if thumbnails else parts[0]


def presets_dir() -> Path:
    return Path(os.environ.get("PATINA_PRESETS") or (REPO / "presets"))


def _preset_description(p: Path) -> str:
    lines = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        lines.append(line.lstrip("#").strip())
    text = " ".join(lines)
    return re.sub(rf"^{re.escape(p.name)}:\s*", "", text)


def tool_list_presets() -> str:
    d = presets_dir()
    items = [{"name": p.stem, "description": _preset_description(p), "path": str(p.resolve())}
             for p in sorted(d.glob("*.pat"))] if d.is_dir() else []
    return json.dumps({"presets": items}, indent=2, ensure_ascii=False)


def tool_get_preset(name: str) -> str:
    d = presets_dir()
    stem = Path(name).stem if name else ""
    p = d / f"{stem}.pat"
    if not stem or not p.is_file():
        from patina.lang.sig import suggest

        known = sorted(x.stem for x in d.glob("*.pat")) if d.is_dir() else []
        sug = suggest(stem, known)
        raise ToolError([Diagnostic("E201", f"no preset named '{name}'",
                                    (f"did you mean '{sug[0]}'? " if sug else "") + "presets: " + ", ".join(known),
                                    data={"suggestions": sug})])
    return p.read_text(encoding="utf-8")


def tool_check(recipe: str) -> str:
    if isinstance(recipe, str) and "\n" not in recipe and recipe.strip().endswith(".asset"):
        from patina.mcp_assets import tool_check_asset

        return tool_check_asset(recipe)
    path, was_text = recipe_file(recipe)
    ok, diags, h, n_nodes = cli.check_recipe(path)
    extra: dict[str, Any] = {"recipe_path": path}
    if ok:
        extra.update(ir_hash=h, nodes=n_nodes)
    return diagnostics_answer(diags, **extra)


def _ns(**kw) -> SimpleNamespace:
    base = dict(device=None, profile=False, map=None, output=None, relief=0.02, json=True, o=None, against=None,
                panels=None, crop=None)
    base.update(kw)
    return SimpleNamespace(**base)


def _render_sheet(path: str, against: str | None, size: int, width: int | None,
                  one_to_one: bool = False, panels: list[str] | None = None,
                  crop: list[int] | None = None, supersample: int = 1) -> tuple[list, float]:
    def work():
        kind = "ab" if against else ("crop" if crop else ("panels" if panels else "sheet"))
        out = out_root() / "renders" / (
            f"{Path(path).stem}.{_content_key(path, against, size, width, one_to_one, tuple(panels or ()), tuple(crop or ()), *([supersample] if supersample > 1 else []))}."
            f"{kind}.png")
        a = _ns(file=path, against=against, size=size, width=width, one_to_one=one_to_one,
                panels=list(panels) if panels else None, crop=list(crop) if crop else None, supersample=supersample)
        return cli.make_sheet(a, out=out)

    (sr, out, rep), waited = locked(work)
    img, info = image_content(out)
    if against:
        codes = {"a": [d.get("code") for d in rep.get("diagnostics_a", [])],
                 "b": [d.get("code") for d in rep.get("diagnostics_b", [])]}
    else:
        codes = [d.get("code") for d in rep.get("diagnostics", [])]
    head = {"ok": True, "image": info, "warnings": codes, "queued_ms": round(waited, 1)}
    return [sr.text + "\n\n" + json.dumps(head, ensure_ascii=False), img], waited


def _inspect(path: str, names: list[str], size: int):
    """inspect_values under the lock -> (stats lines, items with image info, images, (diags, hash, adapter),
    ms queued)."""
    def work():
        d = out_root() / "renders" / f"{Path(path).stem}.{_content_key(path, size, tuple(names))}"
        a = _ns(file=path, names=list(names), size=size, o=str(d))
        return cli.inspect_values(a)

    (items, diags, h, adapter, arrays), waited = locked(work)
    lines, images = [], []
    for item in items:
        lines.append(cli.stats_line(f"{item['name']} ({item['ref']})", arrays[item["name"]]))
        lines.append(f"  type: {item['type']}")
        img, info = image_content(Path(item["image"]))
        item["image"] = info
        images.append(img)
    return lines, items, images, (diags, h, adapter), waited


def _supersample(k) -> int:
    from patina.core.evaluator import SUPERSAMPLE

    if isinstance(k, bool) or k not in SUPERSAMPLE:
        raise ToolError([Diagnostic("E205", f"supersample = {k!r} is not one of {', '.join(map(str, SUPERSAMPLE))}",
                                    "2 renders at twice the size and shrinks the maps, as an export does")])
    return int(k)


def tool_render(recipe: str, view: str = "sheet", size: int = 512, against: str | None = None,
                width: int = 1536, one_to_one: bool = False, panels: list[str] | None = None,
                crop: list[int] | None = None, supersample: int = 1) -> list:
    size = _size(size, hi=2048)
    path, _ = recipe_file(recipe)
    view = (view or "sheet").strip()
    if view == "sheet":
        try:
            width = cli._sheet_width(str(int(width)))
        except (ArgumentTypeError, ValueError, TypeError):
            raise ToolError([Diagnostic("E205", f"width = {width!r} is outside 512 to 4096",
                                        "the default 1536 fits the client's image limit")]) from None
        apath = recipe_file(against)[0] if against else None
        if isinstance(panels, str):
            panels = [panels]
        strip = bool(panels) or bool(crop)
        parts, _ = _render_sheet(path, apath, size, None if (one_to_one or strip) else width, bool(one_to_one),
                                 panels or None, crop or None, _supersample(supersample))
        return parts
    if supersample != 1:
        raise ToolError([Diagnostic("E213", "supersample= works with view='sheet' only", "render the sheet, or leave it out")])
    if against:
        raise ToolError([Diagnostic("E213", "against= works with view='sheet' only",
                                    "render the sheet with against=, or inspect the value in both recipes")])
    lines, items, images, (diags, h, adapter), waited = _inspect(path, [view], size)
    from mcp.types import TextContent

    text = "\n".join(lines) + f"\n{size}x{size} on {adapter}"
    if diags:
        text += "\n" + format_text(diags)
    head = {"ok": True, "ir_hash": h, "image": items[0]["image"], "queued_ms": round(waited, 1),
            "warnings": [d.code for d in diags]}
    return [TextContent(type="text", text=text + "\n\n" + json.dumps(head, ensure_ascii=False)), images[0]]


def tool_inspect(recipe: str, targets: list[str], size: int = 512) -> list:
    from mcp.types import TextContent

    if isinstance(targets, str):
        targets = [targets]
    if not targets:
        raise ToolError([Diagnostic("E203", "no targets given",
                                    "for example inspect(recipe, ['layer:rust.alpha', 'grunge', 'roughness'])")])
    if len(targets) > MAX_TARGETS:
        raise ToolError([Diagnostic("E213", f"{len(targets)} targets; at most {MAX_TARGETS} per call",
                                    "split them over several calls")])
    size = _size(size, hi=2048)
    path, _ = recipe_file(recipe)
    lines, items, images, (diags, h, adapter), waited = _inspect(path, list(dict.fromkeys(targets)), size)
    out: list[Any] = []
    text = "\n".join(lines) + f"\n{size}x{size} on {adapter}"
    if diags:
        text += "\n" + format_text(diags)
    for it in items:
        it.pop("histogram_0_1", None)
    out.append(TextContent(type="text", text=text + "\n\n" + json.dumps(
        {"ok": True, "ir_hash": h, "queued_ms": round(waited, 1), "warnings": [d.code for d in diags],
         "items": [{"name": it["name"], "ref": it["ref"], "type": it["type"], "image": it["image"]}
                   for it in items]}, ensure_ascii=False)))
    for it, img in zip(items, images):
        out.append(TextContent(type="text", text=f"{it['name']}: {it['image']['path']}"))
        out.append(img)
    return out


def tool_stats(recipe: str, targets: list[str] | None = None, size: int = 512,
               above: list[float] | None = None, base_dir: str | None = None,
               parts: list[str] | None = None, materials: list[str] | None = None) -> str:
    """Numbers only (no image): `patina stats --json`. An asset recipe goes to its atlas material
    (patina.mcp_assets.tool_stats_asset)."""
    if isinstance(targets, str):
        targets = [targets]
    targets = list(dict.fromkeys(targets or []))
    if len(targets) > 4 * MAX_TARGETS:
        raise ToolError([Diagnostic("E213", f"{len(targets)} targets; at most {4 * MAX_TARGETS} per call",
                                    "split them over several calls")])
    if above is not None:
        above = [float(x) for x in ([above] if isinstance(above, (int, float)) else above)][:8]
    size = _size(size, hi=2048)
    from patina import mcp_assets

    if mcp_assets.looks_like_asset(recipe):
        return mcp_assets.tool_stats_asset(recipe, targets, size, above, base_dir, parts, materials)
    if parts or materials:
        raise ToolError([Diagnostic("E213", "parts= and materials= are for an asset recipe",
                                    "a tiling material has no parts or material slots")])
    path, _ = recipe_file(recipe)

    def work():
        return cli.stats_values(_ns(file=path, names=targets, size=size, above=above))

    (rep, diags), waited = locked(work)
    rep["queued_ms"] = round(waited, 1)
    rep["text"] = cli.stats_text(rep, diags)
    return json.dumps(rep, ensure_ascii=False)


def _export_error_class():
    try:
        from patina.export import ExportError
    except Exception:  # noqa: BLE001 - not built yet, or broken: no class to match
        return None
    return ExportError


def _exporter():
    try:
        import patina.export as ex
    except ImportError as e:
        raise ToolError([Diagnostic("E609", f"export not available in this build ({e})",
                                    "render the channels with render(view=...) instead, or update patina")]) from None
    fn = getattr(ex, "export_material_full", None) or getattr(ex, "export_material", None)
    if fn is None:
        raise ToolError([Diagnostic("E609", "export not available in this build (patina.export has no "
                                            "export_material)", "update patina")])
    return ex, fn


def tool_export(recipe: str, out_dir: str, size: int = 2048, profile: str = "png", key: str | None = None,
                normal: str | None = None, supersample: int | None = None) -> str:
    ex, fn = _exporter()
    if supersample is not None:
        supersample = _supersample(supersample)
    if not out_dir or not str(out_dir).strip():
        raise ToolError([Diagnostic("E601", "no out_dir given", "pass a folder for the exported files")])
    path, _ = recipe_file(recipe)
    out = Path(out_dir).expanduser()
    if not out.is_absolute():
        out = (Path.cwd() / out)
    out = out.resolve()

    def work():
        return fn(path, out, size=int(size), profile=profile, key=key, normal=normal, supersample=supersample)

    result, waited = locked(work)
    files = getattr(result, "files", result)
    warnings = list(getattr(result, "warnings", None) or [])
    if not warnings:
        manifest = out / "export.json"
        try:
            warnings = json.loads(manifest.read_text(encoding="utf-8")).get("warnings", []) or []
        except (OSError, ValueError, AttributeError):
            warnings = []
    listing = []
    for f in files or []:
        listing.append({"path": str(getattr(f, "path", f)), "bytes": getattr(f, "bytes", None),
                        "kind": getattr(f, "kind", None), "channel": getattr(f, "channel", None)})
    wd = [cli._diag_from_dict(w) if isinstance(w, dict) else w for w in warnings]
    return json.dumps({"ok": True, "out_dir": str(out), "profile": profile, "size": int(size),
                       "supersample": (getattr(result, "settings", None) or {}).get("supersample"),
                       "files": listing, "queued_ms": round(waited, 1),
                       "diagnostics": _diag_json(wd), "text": format_text(wd)}, indent=2, ensure_ascii=False)


def tool_analyze_reference(image_path: str, palette: int = 6, crops: int = 3,
                           crop_px: int = 256, include_scans: bool = True):
    """Deconstruct any single reference image or .dds into a 4x2 breakdown sheet + numeric blueprint."""
    from mcp.types import TextContent
    from patina.preview import analyze as AN

    src = Path(image_path).expanduser()
    if not src.is_absolute():
        src = (Path.cwd() / src)
    src = src.resolve()
    if not src.is_file():
        raise ToolError([Diagnostic("E100", f"reference image not found: {src}",
                                    "pass a path to an existing .png, .jpg, .tga, or .dds file")])
    out_dir = out_root() / "analyze"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"{_safe_name(src.stem)}_{_content_key(str(src), palette, crops, crop_px)}.deconstruct.png"
    scan_root = (REPO / "reference" / "quixel") if include_scans else None
    report, viz = AN.analyze_image(src, scan_root=scan_root, k_colors=int(palette))
    sheet = AN.build_deconstruct_sheet(report, viz)
    sheet.save(out_png)
    img, info = image_content(out_png)
    payload = json.dumps({"ok": True, "image": info, "report": report,
                          "text": AN.format_report(report)}, indent=2, ensure_ascii=False)
    return [TextContent(type="text", text=payload), img]


def tool_probe_reference(image_path: str, at: list[list[float]] | None = None,
                         line: list[float] | None = None, crop_px: int = 96):
    """Microscope + high-pass + 1D cross-section probe of specific spots or auto-detected features."""
    from mcp.types import TextContent
    from patina.preview import probe as PR

    src = Path(image_path).expanduser()
    if not src.is_absolute():
        src = (Path.cwd() / src)
    src = src.resolve()
    if not src.is_file():
        raise ToolError([Diagnostic("E100", f"reference image not found: {src}",
                                    "pass a path to an existing .png, .jpg, .tga, or .dds file")])
    spots = [(float(p[0]), float(p[1])) for p in at] if at else None
    line_t = (float(line[0]), float(line[1]), float(line[2]), float(line[3])) if (line and len(line) == 4) else None
    out_dir = out_root() / "probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"{_safe_name(src.stem)}_{_content_key(str(src), spots, line_t, crop_px)}.probe.png"
    report, viz = PR.probe_image(src, spots=spots, line=line_t, crop_px=int(crop_px))
    sheet = PR.build_probe_sheet(report, viz)
    sheet.save(out_png)
    img, info = image_content(out_png)
    payload = json.dumps({"ok": True, "image": info, "report": report,
                          "text": PR.format_probe_report(report)}, indent=2, ensure_ascii=False)
    return [TextContent(type="text", text=payload), img]


def tool_get_style(name: str | None = None) -> str:
    """Return the active project art style (patina.style.json) or a named built-in style."""
    from patina import style as ST

    try:
        data, path = ST.load_style(name)
    except FileNotFoundError as e:
        info = ST.list_styles_info()
        return json.dumps({"ok": False, "error": str(e), **info}, indent=2, ensure_ascii=False)
    return json.dumps({"ok": True, "path": str(path), "style": data,
                       "text": ST.format_style(data, path)}, indent=2, ensure_ascii=False)


def tool_check_realism(recipe: str, reference_path: str | None = None, like: bool = False, kind: str | None = None):
    """Compare a recipe with a reference image or scan folder, or with the natural range of scans: does it look real or like a clean drawing?"""
    from mcp.types import TextContent
    from patina.preview import realism as RL
    from patina.preview.surface import UnknownKind

    ref = Path(reference_path).expanduser().resolve() if reference_path else None
    if ref is not None and not ref.exists():
        raise ToolError([Diagnostic("E100", f"reference not found: {ref}", "pass an existing image or scan folder")])
    path, _ = recipe_file(recipe)

    def work():
        doc, _, _ = cli.load(path, require_material=True)
        try:
            return RL.check_document(doc, ref, like=like, size=1024, kind=kind)
        except UnknownKind as e:
            raise ToolError([Diagnostic("E205", str(e))]) from None

    (rep, viz), _ = locked(work)
    out_dir = out_root() / "realism"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"{_safe_name(Path(path).stem)}_{_content_key(str(path), str(ref), like, kind)}.realism.png"
    RL.build_sheet(rep, viz).save(out_png)
    img, info = image_content(out_png)
    payload = json.dumps({"ok": rep["ok"], "text": RL.text(rep), "image": info, "report": rep}, indent=2, ensure_ascii=False)
    return [TextContent(type="text", text=payload), img]


def tool_study_surface(subject: str, reference_path: str | None = None, names: str | None = None):
    """What a scan's maps say about how the surface is built, or what a recipe lacks beside it."""
    from mcp.types import TextContent
    from patina.preview import study_report as SR
    from patina.tex.scan import ScanError

    ref = Path(reference_path).expanduser().resolve() if reference_path else None
    if ref is not None and not ref.is_dir():
        raise ToolError([Diagnostic("E100", f"no scan folder: {ref}", "pass a folder with albedo, roughness, normal, ao, displacement and asset.json")])
    folder = None if "\n" in subject else Path(subject).expanduser()
    path = str(folder.resolve()) if folder is not None and folder.is_dir() else recipe_file(subject)[0]

    def work():
        try:
            return SR.run(path, ref, names=cli.part_names(names), load=lambda p: cli.load(str(p), require_material=True)[0])
        except ScanError as e:
            raise ToolError([Diagnostic(e.code, str(e), getattr(e, "hint", None))]) from None

    (rep, viz), _ = locked(work)
    out_dir = out_root() / "study"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / f"{_safe_name(Path(path).stem)}_{_content_key(str(path), str(ref), names)}.study.png"
    SR.build_sheet(rep, viz).save(out_png)
    img, info = image_content(out_png)
    short = {k: rep[k] for k in ("notes", "describes", "findings")}
    return [TextContent(type="text", text=json.dumps({"text": SR.text(rep), "image": info, **short}, indent=2, ensure_ascii=False)), img]


def tool_check_style(recipe: str, style: str | None = None, size: int = 512) -> str:
    """Evaluate a recipe and check its rendered PBR maps against the project art style guardrails."""
    import numpy as np
    from patina import style as ST

    n = _size(size, lo=64, hi=2048)
    path, _ = recipe_file(recipe)
    try:
        st_data, st_path = ST.load_style(style, start_dir=Path(path).parent)
    except FileNotFoundError as e:
        raise ToolError([Diagnostic("E100", str(e), "pass style='fallout4_rtx' or create patina.style.json")])

    def work():
        doc, _, _ = cli.load(path)
        if not doc.get("outputs"):
            raise ToolError([Diagnostic("E209", "recipe has no material(...) to style-check",
                                        "add material(base=..., layers=[...])")])
        chans = [c for c in ("albedo", "roughness", "metallic", "normal") if c in doc["outputs"]]
        res = cli._evaluate(doc, chans, n, False)
        maps = {
            "albedo": res.fields["albedo"] if "albedo" in res.fields else np.full((n, n, 3), 0.214, np.float32),
            "roughness": res.fields["roughness"] if "roughness" in res.fields else np.full((n, n), 0.5, np.float32),
            "metallic": res.fields["metallic"] if "metallic" in res.fields else np.zeros((n, n), np.float32),
            "normal": res.fields["normal"] if "normal" in res.fields else np.tile(np.array([0, 0, 1], np.float32), (n, n, 1)),
        }
        return ST.check_maps_against_style(maps, st_data, albedo_is_srgb=False)

    chk, waited = locked(work)
    chk["style_path"] = str(st_path)
    chk["queued_ms"] = round(waited, 1)
    chk["text"] = ST.format_style_check(chk, Path(path).name)
    return json.dumps(chk, indent=2, ensure_ascii=False)


# --------------------------------------------------------------------------- the server


INSTRUCTIONS = (
    "patina makes PBR materials (colour, roughness, metallic, height, normal) from short recipes. Call `guide` once at the start of "
    "a session, before anything else. To remake a picture or a game texture: `start` (lists finished materials; then the one that "
    "comes closest, with the original), then `compare` after every change: look at the picture, fix the worst thing or the one it "
    "names. Nothing comes close: `measure` the original and write a recipe of your own, with your own code for every pixel where a "
    "shape needs it. A texture that sits on a mesh (trim, atlas) keeps every part exactly where the original has it. "
    "If a project art style is active (patina.style.json or a named style like 'fallout4_rtx'), call `get_style` at the start and "
    "`check_style` before exporting. Against a scan with all its maps: `study_surface` and `check_realism`. "
    "The person can have the material open in a page (`patina gui`): call `look` with the path after every save. It shows exactly what is in "
    "the file, as the person sees it, and says what they changed or wrote; answer them with `show`. "
    "Every tool takes the full recipe text or a path to a .pat file; nothing is remembered between calls. "
    "Mesh assets (.asset): guide('mesh'), then list_ops -> check_asset -> build_mesh -> asset_sheet -> render_asset -> export_asset."
)

ORIGINAL_HELP = "path of the picture to remake (.png, .jpg, .tga, .dds)"
RECIPE_HELP = "the recipe text itself, or a path to a .pat file (or a compiled IR .json)"


def unknown_arguments(tool: str, given, known) -> list[Diagnostic]:
    """E202 for every argument a tool does not take (the SDK would drop it silently)."""
    from patina.lang.sig import suggest

    known = list(known)
    out = []
    for k in given:
        if k in known:
            continue
        sug = suggest(str(k), known)
        out.append(Diagnostic("E202", f"{tool}(): unknown argument '{k}'",
                              (f"did you mean '{sug[0]}'? " if sug else "") + f"{tool} takes: " + ", ".join(known),
                              data={"argument": k, "valid": known, "suggestions": sug}))
    return out


def _server_class():
    """FastMCP that answers an unknown argument with E202 instead of ignoring it."""
    from mcp.server.fastmcp import FastMCP
    from mcp.types import TextContent

    class PatinaMCP(FastMCP):
        async def call_tool(self, name, arguments):
            tool = self._tool_manager.get_tool(name)
            if tool is not None and isinstance(arguments, dict):
                known = list(tool.fn_metadata.arg_model.model_fields)
                bad = unknown_arguments(name, arguments, known)
                if bad:
                    return [TextContent(type="text", text=diagnostics_answer(bad))]
            return await super().call_tool(name, arguments)

    return PatinaMCP


def build_server():
    """The FastMCP server with its tools (docs/mcp.md)."""
    from mcp.types import ToolAnnotations
    mcp = _server_class()("patina", instructions=INSTRUCTIONS, log_level="WARNING")
    ro = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
    writes = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False)

    @mcp.tool(annotations=ro, structured_output=False)
    async def guide(topic: Annotated[str | None, Field(description="nothing for the first page; " + "; ".join(
            f"'{k}': {v}" for k, v in cli.GUIDE_TOPICS.items()))] = None) -> str:
        """How to make a texture with patina, on one page: remake a picture, a recipe, own code for every pixel,
        the tools, what makes it look real. Read it once per session, before anything else."""
        return safe(tool_guide)(topic)

    @mcp.tool(annotations=writes, structured_output=False)
    async def start(name: Annotated[str | None, Field(description="which material; nothing lists them")] = None,
                    original: Annotated[str | None, Field(description=ORIGINAL_HELP)] = None,
                    folder: Annotated[str | None, Field(description="folder for recipe.pat, the measured values and the pictures")] = None,
                    options: Annotated[str | None, Field(description="options for measuring, as for `patina start`, e.g. '--rows light --share rust=#6b3a20'")] = None,
                    force: Annotated[bool, Field(description="write recipe.pat anew when there is one (the old one is lost)")] = False):
        """The fastest way to remake a picture: a finished material (steel, boards, stone, concrete, asphalt, lawn ..) that
        takes places, colours and wear from the original. Writes a recipe to go on with, and shows it beside the original."""
        return await in_worker(safe(tool_start), name, original, folder, options, force)

    @mcp.tool(annotations=writes, structured_output=False)
    async def measure(original: Annotated[str, Field(description=ORIGINAL_HELP)],
                      folder: Annotated[str, Field(description="folder of the recipe; original.measured.pat is written there")],
                      options: Annotated[str | None, Field(description="as for `patina measure`, e.g. '--pieces dark --spots light --level'")] = None):
        """Read a picture and write what stands where as values for a recipe: colour, brightness and wear by place, outlines of
        bricks, boards and stones, bolts, cracks, painted lines. In the recipe: use("original.measured.pat")."""
        return await in_worker(safe(tool_measure), original, folder, options)

    @mcp.tool(annotations=writes, structured_output=False)
    async def compare(recipe: Annotated[str, Field(description=RECIPE_HELP)],
                      original: Annotated[str, Field(description=ORIGINAL_HELP)],
                      at: Annotated[list[float] | None, Field(description="middle of the cut at full size, as fractions [x, y]")] = None,
                      final: Annotated[bool, Field(description="smoother edges; at the end")] = False,
                      size: Annotated[int, Field(description="texels, power of two")] = 2048):
        """A recipe beside the picture it remakes: the original, yours in low light, yours as plain colour, a cut at full size;
        in numbers what differs, and the one thing to do next. After every change: look at it, fix the worst thing."""
        return await in_worker(safe(tool_compare), recipe, original, at, final, size)

    @mcp.tool(annotations=writes, structured_output=False)
    async def look(recipe: Annotated[str | None, Field(description="path of the .pat file, or of an .asset with a model (nothing: the one the open page shows)")] = None,
                   about: Annotated[str | None, Field(description="what this version is, in a few words, for the versions on the page: 'crisper notches'")] = None,
                   only: Annotated[list[str] | None, Field(description="fewer and larger pictures: tile, cut, ball, floor, repeat, page (what the person sees), "
                                                                       "original, colour, roughness, metal, height, normal, shading, glow, opacity; for a model: page, front, back, close, clay")] = None,
                   at: Annotated[list[float] | None, Field(description="a place as fractions [x, y] of the tile, cut out at full size; for a model [x, y, z] in metres")] = None,
                   zoom: Annotated[float | None, Field(description="of the cut-out: 1 = one pixel for each of the texture, 2 = twice as large")] = None,
                   light: Annotated[str | None, Field(description="front, low, left, right, top, bottom or 'x,y' (nothing: as on the page)")] = None,
                   before: Annotated[bool | int | None, Field(description="before and after in one picture: true = the version before, a number = that version")] = None,
                   show: Annotated[str | None, Field(description="say this to the person on the page, and turn the page to what at, only and light ask for")] = None,
                   wait: Annotated[float | None, Field(description="first wait up to so many seconds until the person has written or changed something; 50 suits most clients")] = None):
        """After every save: one picture of the recipe as it is in the file now, in the light and at the place the person has on the page of
        `patina gui`; warnings; and what the person changed and wrote there. Works without a page too."""
        return await in_worker(safe(tool_look), recipe, about, only, at, zoom, light, before, show, wait)

    @mcp.tool(annotations=ro, structured_output=False)
    async def list_nodes(category: Annotated[str | None, Field(
            description="only this category (noise, pattern, tone, filter, height, colour, math, ...)")] = None) -> str:
        """Every node: name, category, signature and a one-line description."""
        return await in_worker(safe(tool_list_nodes), category)

    @mcp.tool(annotations=ro, structured_output=False)
    async def describe_node(names: Annotated[list[str], Field(description="node names, e.g. ['fbm', 'levels']")],
                            thumbnails: Annotated[bool, Field(
                                description="also return a small picture of each node with default parameters")]
                            = False):
        """Full signature, inputs, outputs, parameter ranges and defaults of the named nodes; also the layer
        height modes (height_max, add, ...) and mask_of/alpha_of, with units and an example."""
        return await in_worker(safe(tool_describe_node), names, thumbnails)

    @mcp.tool(annotations=ro, structured_output=False)
    async def list_presets() -> str:
        """The preset recipes (name, description, path). Start a new material from the closest one."""
        return await in_worker(safe(tool_list_presets))

    @mcp.tool(annotations=ro, structured_output=False)
    async def get_preset(name: Annotated[str, Field(description="preset name from list_presets")]) -> str:
        """The recipe text of a preset, ready to edit and pass to check/render."""
        return await in_worker(safe(tool_get_preset), name)

    @mcp.tool(annotations=ro, structured_output=False)
    async def check(recipe: Annotated[str, Field(description=RECIPE_HELP)]) -> str:
        """Validate a recipe without rendering: every error of a stage at once, each with a code and a hint
        (JSON: ok, ir_hash, diagnostics, text)."""
        return await in_worker(safe(tool_check), recipe)

    @mcp.tool(annotations=writes, structured_output=False)
    async def render(recipe: Annotated[str, Field(description=RECIPE_HELP)],
                     view: Annotated[str, Field(description=(
                         "'sheet' (lit views, every channel, readout with statistics and warnings), or one "
                         "value: a material channel (albedo, roughness, metallic, height, normal, ao, "
                         "emissive), a recipe variable, 'name.output', 'layer:NAME.mask|alpha|<channel>' "
                         "or 'base.<channel>'"))] = "sheet",
                     size: Annotated[int, Field(description="texture size, power of two, 16 to 2048")] = 512,
                     against: Annotated[str | None, Field(description=(
                         "with view='sheet': a second recipe (text or path), usually the previous version; "
                         "gives an A/B sheet with difference views"))] = None,
                     width: Annotated[int, Field(description="sheet width in pixels, 512 to 4096")] = 1536,
                     one_to_one: Annotated[bool, Field(description=(
                         "lay the sheet out at one texel per pixel (size 128 to 1024; width is then "
                         "4 x size + 40 and ignored). The image sent back is scaled to the client's limit; "
                         "the PNG on disk (image.path) is 1:1"))] = False,
                     panels: Annotated[list[str] | None, Field(description=(
                         "view='sheet' of a material: only these panels, side by side at 1:1 (each size "
                         "pixels, size 128 to 2048): rake_ul, rake_lr, sphere, tiled, albedo, normal, roughness, "
                         "metallic, height, ao, emissive"))] = None,
                     crop: Annotated[list[int] | None, Field(description=(
                         "[x, y, w] or [x, y, w, h] in texels: cut every panel to this region at 1:1 (without "
                         "panels: rake_ul, albedo, roughness, height); a small image even at size 2048"))] = None,
                     supersample: Annotated[int, Field(description=(
                         "view='sheet': render at 1, 2, 4 or 8 times the size and shrink the maps, as an export does "
                         "(2); finer and cleaner, about four times the time for 2"))] = 1):
        """Render the material sheet (or one value) and return it as an image with the readout. The full
        PNG is also written to disk; its path is in the answer."""
        return await in_worker(safe(tool_render), recipe, view, size, against, width, one_to_one, panels, crop, supersample)

    @mcp.tool(annotations=writes, structured_output=False)
    async def inspect(recipe: Annotated[str, Field(description=RECIPE_HELP)],
                      targets: Annotated[list[str], Field(description=(
                          "values to show: recipe variables, 'name.output', material channels, "
                          "'layer:NAME.mask', 'layer:NAME.alpha', 'layer:NAME.<channel>', 'base.<channel>'"))],
                      size: Annotated[int, Field(description="texture size, power of two, 16 to 2048")] = 512):
        """One image per target with min, max, mean and percentiles: find out why the sheet looks wrong."""
        return await in_worker(safe(tool_inspect), recipe, targets, size)

    @mcp.tool(annotations=ro, structured_output=False)
    async def stats(recipe: Annotated[str, Field(description=RECIPE_HELP)],
                    targets: Annotated[list[str] | None, Field(description=(
                        "values to measure, as for inspect; empty: the material channels"))] = None,
                    size: Annotated[int, Field(description="texture size, power of two, 16 to 2048")] = 512,
                    above: Annotated[list[float] | None, Field(description=(
                        "thresholds for 'share above' (default 0.05, 0.5, 0.95)"))] = None,
                    base_dir: Annotated[str | None, Field(description=(
                        "asset recipe text only: the folder its relative paths start from"))] = None,
                    parts: Annotated[list[str] | None, Field(description=(
                        "asset only: measure only the texels of these parts, e.g. ['lid']"))] = None,
                    materials: Annotated[list[str] | None, Field(description=(
                        "asset only: measure only the texels of these material slots, e.g. ['paint']"))]
                    = None) -> str:
        """Numbers only, no image (cheap; does not count as a render): min, max, mean, percentiles
        1/5/50/95/99 and the share above thresholds per target, each layer's coverage and on-top share,
        and the warnings. Also takes an asset recipe (.asset): its atlas material's channels over the
        UV islands, layer coverage and visible share, height in mm, seam ratios (builds the mesh); with
        parts= / materials= only those texels. The asset answer starts with the readable text."""
        return await in_worker(safe(tool_stats), recipe, targets, size, above, base_dir, parts, materials)

    @mcp.tool(annotations=writes, structured_output=False)
    async def analyze_reference(
        image_path: Annotated[str, Field(description="path to a reference image (.png, .jpg, .tga, or DX10/BCn .dds)")],
        palette: Annotated[int, Field(description="number of dominant k-means palette colours (default 6)")] = 6,
        crops: Annotated[int, Field(description="number of auto-selected high-detail zoomed crops (default 3)")] = 3,
        crop_px: Annotated[int, Field(description="size of each detail crop in source pixels (default 256)")] = 256,
        include_scans: Annotated[bool, Field(description="rank top-3 nearest local reference/quixel scans for scan(...)")] = True,
    ):
        """Deconstruct a single reference texture or low-res game .dds into a 4x2 breakdown sheet (zoomed
        detail crops, 2x2 tile check, Sobel edges, palette clusters) plus exact hex palette, luminance
        spread, FFT grid counts, V/H/D streak directions, and nearest local scans. Always call this first
        when recreating a reference texture."""
        return await in_worker(safe(tool_analyze_reference), image_path, palette, crops, crop_px, include_scans)

    @mcp.tool(annotations=writes, structured_output=False)
    async def probe_reference(
        image_path: Annotated[str, Field(description="path to a reference image (.png, .jpg, .tga, or DX10/BCn .dds)")],
        at: Annotated[list[list[float]] | None, Field(
            description="optional list of [x, y] spots to probe (0..1 fraction or pixels, max 4); omit for auto 4 feature archetypes")] = None,
        line: Annotated[list[float] | None, Field(
            description="optional [x0, y0, x1, y1] line to slice across a seam, crack, or weld")] = None,
        crop_px: Annotated[int, Field(description="source window size in pixels (default 96)")] = 96,
    ):
        """4x-8x microscope probe of specific spots or auto-detected features (seam/line, stain/accent,
        dark pit/rivet, bright flake) with high-pass micro-structure, 1D cross-section profile, exact
        widths in tile fractions, RGB colour strip, and along-line rhythm detection."""
        return await in_worker(safe(tool_probe_reference), image_path, at, line, crop_px)

    @mcp.tool(annotations=ro, structured_output=False)
    async def get_style(name: Annotated[str | None, Field(
        description="style name (e.g. 'fallout4_rtx', 'photoreal_modern', 'stylized_painterly') or path; omit to auto-load patina.style.json")] = None) -> str:
        """Read the active project art style (era, age, anchor palette, PBR guardrails, preferred scans, rules).
        Call at the start of a session to keep all materials in a project visually consistent."""
        return await in_worker(safe(tool_get_style), name)

    @mcp.tool(annotations=ro, structured_output=False)
    async def check_realism(
        recipe: Annotated[str, Field(description=RECIPE_HELP)],
        reference_path: Annotated[str | None, Field(description="the original image, or a photo or scan folder of the same kind of material (then like=true). Left out: the natural range of scanned surfaces")] = None,
        like: Annotated[bool, Field(description="the reference is another sample of the same kind of material: compare its character, not its layout and colour")] = False,
        kind: Annotated[str | None, Field(description="kind of material: asphalt, bark, forest floor, masonry, painted metal, rocky ground, sand, snow, water")] = None,
    ):
        """Does the recipe look like the real thing or like a clean drawing of it? Checks blur, plain noise, relief, gloss,
        normals against height and patches that repeat; beside the original picture also broad dirt and age patches,
        ruled-straight lines, empty faces, colour variety, local colour casts, and dark openings (windows, arches) that
        are painted on instead of sunk in the height. Not done until ok is true."""
        return await in_worker(safe(tool_check_realism), recipe, reference_path, like, kind)

    @mcp.tool(annotations=ro, structured_output=False)
    async def study_surface(
        subject: Annotated[str, Field(description="a scan folder to learn from, or a recipe (text or path) to compare")],
        reference_path: Annotated[str | None, Field(description="scan folder of the same kind of material, to compare the recipe with")] = None,
        names: Annotated[str | None, Field(description="what to call the two parts, the one that stands higher first: 'brick,mortar'")] = None,
    ):
        """Reads PBR maps the way a texture artist does. A scan folder alone: its parts, the cross-section over their border (does the joint
        sink as a U, is the rim darker), and for every size of detail what high and low spots do to the colour: what to build, before the
        first line of a recipe. Recipe and scan: what the recipe lacks, the most visible first, each with the setting that deals with it."""
        return await in_worker(safe(tool_study_surface), subject, reference_path, names)

    @mcp.tool(annotations=ro, structured_output=False)
    async def check_style(
        recipe: Annotated[str, Field(description=RECIPE_HELP)],
        style: Annotated[str | None, Field(description="style name or path (default: auto-detect patina.style.json)")] = None,
        size: Annotated[int, Field(description="evaluation size, power of two, 64 to 2048")] = 512,
    ) -> str:
        """Evaluate a recipe and check its albedo range, saturation, non-metal roughness, normal micro-relief,
        and metallic cleanliness against the project art style guardrails."""
        return await in_worker(safe(tool_check_style), recipe, style, size)

    @mcp.tool(annotations=writes, structured_output=False)
    async def export(recipe: Annotated[str, Field(description=RECIPE_HELP)],
                     out_dir: Annotated[str, Field(description="folder for the files (created if missing)")],
                     size: Annotated[int, Field(description="texture size, power of two, 16 to 8192")] = 2048,
                     profile: Annotated[str, Field(description=(
                         "'png' (PNG per channel), 'remix' (DDS + Remix material USD) or 'remix-png'"))] = "png",
                     key: Annotated[str | None, Field(description=(
                         "Remix profiles: 16 hex digits, the game texture/material hash to replace"))] = None,
                     normal: Annotated[str | None, Field(description=(
                         "'gl', 'dx' or 'octa'; default: the profile's own"))] = None,
                     supersample: Annotated[int | None, Field(description=(
                         "render at 1, 2, 4 or 8 times the size and shrink the maps; default 2 (1 at size 8192)"))] = None) -> str:
        """Export the finished material: the file list with sizes, and any export warnings."""
        return await in_worker(safe(tool_export), recipe, out_dir, size, profile, key, normal, supersample)

    from patina import mcp_assets

    mcp_assets.register(mcp, ro, writes)
    return mcp


async def _serve() -> None:
    import anyio
    from mcp.server.stdio import stdio_server

    # The protocol owns fd 1. Anything else that writes to stdout (a library, a C driver) would corrupt
    # it, so the real stdout moves to a private fd and fd 1 becomes stderr.
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    proto_out = anyio.wrap_file(io.TextIOWrapper(os.fdopen(proto_fd, "wb", buffering=0), encoding="utf-8",
                                                 write_through=True))
    mcp = build_server()
    async with stdio_server(stdout=proto_out) as (read_stream, write_stream):
        await mcp._mcp_server.run(read_stream, write_stream, mcp._mcp_server.create_initialization_options())


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="patina-mcp", allow_abbrev=False, description="patina MCP server (stdio). See docs/mcp.md.")
    p.add_argument("--out", help=f"folder for recipes and renders (default ${OUT_ENV}, else ./patina-out)")
    p.add_argument("--device", help="cpu, gpu or part of an adapter name (sets PATINA_DEVICE)")
    a = p.parse_args(argv)
    if a.out:
        os.environ[OUT_ENV] = str(Path(a.out).expanduser().resolve())
    if a.device:
        os.environ["PATINA_DEVICE"] = a.device
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr, format="patina-mcp %(levelname)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)
    try:
        import mcp  # noqa: F401
    except ImportError:
        print("patina-mcp needs the MCP SDK: uv sync --extra mcp (or pip install 'patina[mcp]')", file=sys.stderr)
        return 2
    import anyio

    try:
        anyio.run(_serve)
    except KeyboardInterrupt:
        pass
    finally:
        from patina.mesh.client import close_warm_worker

        close_warm_worker()          # the Blender worker the asset tools kept warm
    return 0


if __name__ == "__main__":
    sys.exit(main())
