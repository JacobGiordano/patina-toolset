"""``use("original.measured.pat")``: a recipe takes over the names set in another file of its own folder.

Made for the tables ``patina measure`` writes: they are long, nobody types or reads them, and so they stay out of the recipe itself. Every
``name = value`` and ``def`` of the file is available from that line on, as if it stood there; what the recipe does not use costs nothing.
Only ``.pat`` files in the recipe's folder (or below it), at the top level, not from inside a used file. ``flatten`` puts the text back in
its place: one file that needs no other (export writes that).
"""

from __future__ import annotations

import ast
import copy
from pathlib import Path

from patina.core.diagnostics import Diagnostic

MAX_USED_BYTES = 8 * 1024 * 1024
EXAMPLE = 'use("original.measured.pat")'


def used_name(s: ast.stmt) -> ast.Call | None:
    """The call of a ``use(...)`` line, or None."""
    if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Name) and s.value.func.id == "use":
        return s.value
    return None


def find(call: ast.Call, base: Path | None) -> tuple[Path | None, str, str]:
    """(file, what is wrong, hint)"""
    if len(call.args) != 1 or call.keywords or not isinstance(call.args[0], ast.Constant) or not isinstance(call.args[0].value, str):
        return None, "use takes the name of one .pat file in quotes", EXAMPLE
    name = call.args[0].value
    if base is None:
        return None, f"use(\"{name}\") needs a recipe file: this recipe is plain text without a folder", "save the recipe next to that file, or copy its lines in here"
    p = Path(name)
    full = (base / p).resolve()
    if p.is_absolute() or p.suffix != ".pat" or not full.is_relative_to(base.resolve()):
        return None, f"use(\"{name}\"): only .pat files in the recipe's own folder", EXAMPLE
    if not full.is_file():
        near = sorted(q.name for q in base.glob("*.measured.pat"))
        return None, f"use(\"{name}\"): there is no such file in {base}", f"there is {near[0]}" if near else "patina measure ORIGINAL -o " + name
    if full.stat().st_size > MAX_USED_BYTES:
        return None, f"use(\"{name}\"): the file is larger than {MAX_USED_BYTES // 1024} KB", "measure with fewer --cells"
    return full, "", ""


def expand(src, tree: ast.Module, base: Path | None, parse) -> list[Diagnostic]:
    """Put the statements of used files in the place of the use lines (in ``tree``). ``parse``: patina.lang.parser.parse."""
    diags, body, names = [], [], set()
    for s in tree.body:
        call = used_name(s)
        if call is None:
            body.append(s)
            continue
        path, wrong, hint = find(call, base)
        if path is None:
            diags.append(Diagnostic("E107", wrong, hint, src.file, src.span(s)))
            continue
        shown = str(Path(src.file).parent / call.args[0].value) if Path(src.file).suffix == ".pat" else call.args[0].value
        try:
            inner = parse(path.read_bytes().decode("utf-8"), shown, nested=True)
        except UnicodeDecodeError:
            diags.append(Diagnostic("E100", f"{shown} is not UTF-8 text", None, src.file, src.span(s)))
            continue
        diags += inner.diagnostics
        for t in inner.tree.body if inner.tree is not None else ():
            bad = used_name(t) is not None or (isinstance(t, ast.Expr) and isinstance(t.value, ast.Call))
            if bad:
                diags.append(Diagnostic("E107", "a used file only sets names (name = value) and holds defs", "keep material(...) and use(...) in the recipe itself",
                                        shown, inner.source.span(t)))
                continue
            if isinstance(t, ast.Assign):
                names |= {n.id for x in t.targets for n in ast.walk(x) if isinstance(n, ast.Name)}
            elif isinstance(t, ast.FunctionDef):
                names.add(t.name)
            t = copy.deepcopy(t)
            for n in ast.walk(t):                       # everything it says is reported at the use line
                if hasattr(n, "lineno"):
                    n.lineno, n.col_offset, n.end_lineno, n.end_col_offset = s.lineno, s.col_offset, s.end_lineno, s.end_col_offset
            body.append(t)
    tree.body = body
    tree.used_names = names                             # not reported when unused (checks.unused_name_warnings)
    return diags


def flatten(text: str, base: Path | str) -> str:
    """The recipe with the text of its used files in the place of the use lines."""
    if "use(" not in text:
        return text
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return text
    lines = text.splitlines(keepends=True)
    for s in reversed(tree.body):
        call = used_name(s)
        path = find(call, Path(base))[0] if call is not None else None
        if path is not None:
            inner = path.read_text(encoding="utf-8").rstrip("\n")
            lines[s.lineno - 1:s.end_lineno] = [f"# from {call.args[0].value}\n{inner}\n# end of {call.args[0].value}\n"]
    return "".join(lines)
