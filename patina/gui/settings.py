"""What in a recipe can be changed by hand, and the change written into its text.

``read(text)`` finds every number, colour, choice and switch that stands as a plain value in the recipe: values with a name of their
own (``wear = 0.45``), and the settings of the tools (``masonry(wear=0.45)``) with their range and explanation from the registry.
``apply(text, changes)`` puts new values in their place. It replaces only the value itself: comments, spacing and everything else in
the file stay as they are. A setting is found by where it stands (statement, call, name), so an address stays right while other lines change.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any

HEX = re.compile(r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\Z")
FINE = {"math", "tone", "filter", "distance", "id", "height", "colour"}     # tools whose numbers are fine tuning; the rest shapes the material
SURFACE_RANGES = {"roughness": (0.0, 1.0), "metallic": (0.0, 1.0), "opacity": (0.0, 1.0), "height": (0.0, 1.0)}
OWN_CODE = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
# names that say what a value does; the recipe's own name is shown with the explanation
NAMES = {"seed": "Random pattern", "freq": "Fineness", "octaves": "Steps of detail", "gain": "Strength of the fine detail", "lo": "From", "hi": "To",
         "height_var": "Uneven heights", "course_var": "Uneven rows", "length_var": "Uneven lengths", "size_var": "Uneven sizes", "row_offset": "Shift of every other row",
         "row_jitter": "Random shift of the rows", "vary": "Difference from piece to piece", "gap": "Width of the joints", "uneven": "Crookedness", "count": "Count",
         "relief": "Depth of the relief", "tile_size": "Width of the tile in metres", "ao_radius": "Reach of the shading in hollows", "run_length": "Length of the runs",
         "amount": "Amount", "angle": "Direction", "rough": "Raggedness"}
TOOLS = {"fbm": "Noise", "aniso_noise": "Streaky noise", "perlin": "Noise", "value_noise": "Noise", "white_noise": "Grain", "smoothstep": "Soft edge", "levels": "Contrast",
         "threshold": "Hard edge", "ashlar": "Rows", "worley": "Cells", "mix": "Mix", "blend": "Mix", "add": "Thickness", "height_max": "Filling", "colonies": "Patches",
         "scatter": "Scattered pieces", "seep": "Runs", "smear": "Runs", "trickle": "Trickles", "fractures": "Cracks", "crack_line": "Crack"}
HIDDEN = {"small", "wrap", "name"}               # settings for the checks and the program, not for the look
TILE_SIZE = "how wide the whole texture is in reality; readouts in millimetres follow it, the look does not change"
MODES = ("add", "subtract", "height_max", "height_min", "height_blend", "replace")


@dataclass
class Setting:
    id: str
    label: str
    kind: str                       # number, whole, colour, choice, switch
    value: Any
    span: tuple[int, int] | None    # characters of the text; None: not written in the recipe, the standard value is used
    doc: str = ""
    lo: float | None = None
    hi: float | None = None
    choices: tuple[str, ...] = ()
    line: int = 0
    insert: tuple[int, str] | None = None      # where a value that is not written yet goes, and what stands before it
    fine: bool = False

    def json(self) -> dict:
        d = {"id": self.id, "label": self.label, "kind": self.kind, "value": self.value, "line": self.line, "written": self.span is not None}
        for k in ("doc", "lo", "hi", "choices", "fine"):
            v = getattr(self, k)
            if v is not None and v is not False and v not in ("", ()):
                d[k] = v
        return d


@dataclass
class Group:
    id: str
    title: str
    kind: str                       # own (values with a name), material, layer, step; thing (one part of a model)
    about: str = ""
    line: int = 0
    settings: list[Setting] = field(default_factory=list)
    on: bool | None = None          # layers: does it show?
    note: str = ""                  # what the recipe says about it at the end of the line

    def json(self) -> dict:
        d = {"id": self.id, "title": self.title, "kind": self.kind, "about": self.about, "line": self.line, "note": self.note, "settings": [s.json() for s in self.settings]}
        if self.on is not None:
            d["on"] = self.on
        return d


# --------------------------------------------------------------------------- reading


class _Text:
    """Character positions of the parser's nodes (the parser counts lines and UTF-8 bytes)."""

    def __init__(self, text: str):
        self.text, self.starts, at = text, [], 0
        self.lines = re.split(r"(?<=\n)|(?<=\r)(?!\n)", text)
        for ln in self.lines:
            self.starts.append(at)
            at += len(ln)

    def pos(self, line: int, byte: int) -> int:
        ln = self.lines[line - 1]
        return self.starts[line - 1] + (byte if ln.isascii() else len(ln.encode("utf-8")[:byte].decode("utf-8", "replace")))

    def span(self, n: ast.AST) -> tuple[int, int]:
        return self.pos(n.lineno, n.col_offset), self.pos(n.end_lineno, n.end_col_offset)

    def remark(self, line: int) -> str:
        """The comment at the end of a line that holds one value."""
        ln = self.lines[line - 1]
        return ln.partition("#")[2].strip() if "\"" not in ln and "'" not in ln else re.sub(r"^.*[\"'][^\"'#]*#", "", ln).strip() if re.search(r"[\"'][^\"']*#[^\"']*$", ln) else ""


def _number(n: ast.AST) -> int | float | None:
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        v = _number(n.operand)
        return None if v is None else -v
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return n.value
    return None


def _colour(n: ast.AST) -> str | None:
    if isinstance(n, ast.Constant) and isinstance(n.value, str) and HEX.match(n.value):
        v = n.value.lower()
        return v if len(v) == 7 else "#" + "".join(c * 2 for c in v[1:])
    return None


def _plain(name: str) -> str:
    s = (NAMES.get(name) or TOOLS.get(name) or name).replace("_", " ").strip()
    return s[:1].upper() + s[1:]


def _free_range(v: float) -> tuple[float, float]:
    """A range for a number nothing is known about."""
    if isinstance(v, int) and abs(v) > 1:
        return (0, max(2 * v, v + 4)) if v > 0 else (2 * v, 0)
    if 0 <= v <= 1:
        return 0.0, 1.0
    return (0.0, 2.0 * v) if v > 0 else (2.0 * v, -v if v < -1 else 1.0)


def _slider(lo, hi, v) -> tuple[float | None, float | None]:
    """The tool's own range when it is of use on a slider; a very wide one is narrowed to what lies around the value."""
    if lo is None or hi is None:
        a, b = _free_range(v)
        return (a if lo is None else max(a, lo)), (b if hi is None else min(b, hi))
    if v and (lo, hi) != (0, 1) and hi - lo > 12 * abs(v):
        whole = isinstance(v, int)
        return max(lo, min(0, 4 * v)), min(hi, max(4 * abs(v), 8) if whole else 4 * abs(v))
    return lo, hi


def _builder(name: str):
    """(its settings as a signature like that of a node, the settings themselves) of a builder of models; None when there is no such builder."""
    from patina.lang.sig import ParamSig, Sig
    from patina.model.registry import builders

    b = builders().get(name)
    if b is None:
        return None
    kinds = {"num": "Float", "int": "Int", "bool": "Bool", "choice": "Enum"}
    ps = [ParamSig(k, "Seed" if k == "seed" else kinds[x.kind], x.default, x.lo, x.hi, x.choices or None, x.doc) for k, x in b.settings.items()]
    return Sig(name, params=ps), b.settings


class _Reader:
    def __init__(self, text: str, registry):
        from patina.lang.sig import merged_sig

        self.t, self.groups, self.reg = _Text(text), {}, registry
        self.sig = lambda name: merged_sig(name, registry)
        self.things = "model(" in text                          # a model: its calls are builders, and each of them is a group of its own
        self.about = self._remarks()

    def _remarks(self) -> dict[str, str]:
        """What the head of the recipe says about its values: ``# change:  chips (nicks and knocked-off corners), ...``"""
        out = {}
        for ln in self.t.lines:
            if ln.startswith("#"):
                for name, what in re.findall(r"\b([a-z_][a-z0-9_]*) \(([^()]+)\)", ln):
                    out.setdefault(name, what)
        return out

    def group(self, id: str, **kw) -> Group:  # noqa: A002
        if id not in self.groups:
            self.groups[id] = Group(id, **kw)
        return self.groups[id]

    # ------------------------------------------------------------- statements

    def module(self, tree: ast.Module) -> list[Group]:
        seen: dict[str, int] = {}
        for s in tree.body:
            if isinstance(s, OWN_CODE):
                continue
            if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
                name, value = s.targets[0].id, s.value
            elif isinstance(s, ast.Assign):
                self.unpacked(s)
                continue
            elif isinstance(s, ast.Expr):
                f = s.value.func if isinstance(s.value, ast.Call) else None
                name, value = f.id if isinstance(f, ast.Name) else "line", s.value
                if name == "use":
                    continue
            else:
                continue
            seen[name] = seen.get(name, 0) + 1
            key = name if seen[name] == 1 else f"{name}~{seen[name]}"
            if self.own(key, name, value):
                continue
            self.expression(key, name, value)
        return [g for g in self.groups.values() if g.settings or g.on is not None]

    def own(self, key: str, name: str, value: ast.AST) -> bool:
        """``wear = 0.45`` or ``paint = "#8fa488"``: a value with a name."""
        v, c = _number(value), _colour(value)
        flag = value.value if isinstance(value, ast.Constant) and isinstance(value.value, bool) else None
        if v is None and c is None and flag is None:
            return False
        g = self.group("own", title="Main values", kind="own", line=value.lineno)
        doc = self.t.remark(value.lineno) or self.about.get(name, "")
        if c is not None:
            g.settings.append(Setting(f"own/{key}", _plain(name), "colour", c, self.t.span(value), doc, line=value.lineno))
        elif flag is not None:
            g.settings.append(Setting(f"own/{key}", _plain(name), "switch", flag, self.t.span(value), doc, line=value.lineno))
        else:
            lo, hi = _free_range(v)
            whole = isinstance(v, int) and (abs(v) > 1 or name in ("seed", "count", "cols", "rows"))
            g.settings.append(Setting(f"own/{key}", _plain(name), "whole" if whole else "number", v, self.t.span(value), doc, lo, hi, line=value.lineno))
        return True

    def unpacked(self, s: ast.Assign) -> None:
        """``cols, rows = 7, 20``"""
        t = s.targets[0]
        if isinstance(t, ast.Tuple) and isinstance(s.value, ast.Tuple) and len(t.elts) == len(s.value.elts):
            for a, b in zip(t.elts, s.value.elts, strict=True):
                if isinstance(a, ast.Name):
                    self.own(a.id, a.id, b)

    # ------------------------------------------------------------- calls

    def expression(self, key: str, name: str, value: ast.AST) -> None:
        calls = []
        self._calls(value, calls)
        if self.things:
            place, built = {}, [c for c in calls if isinstance(c.func, ast.Name) and _builder(c.func.id)]
            for x in (x for x in ast.walk(value) if isinstance(x, (ast.List, ast.Tuple))):          # one without a name is called after its place in the list
                place |= {id(c): i for i, e in enumerate(x.elts) for c in ast.walk(e) if id(c) not in place}
            for c in built:
                self.thing(c, name if len(built) == 1 and name != "model" else None, key, place.get(id(c), 0))
            return
        first = next((self._name(c) for c in calls if self.sig(self._name(c)) and self._name(c) not in ("surface", "layer", "material")), "")
        if name == "material":
            g = self.group(key, title="Whole material", kind="material", line=value.lineno)
        else:
            short = len(name) <= 2 and first
            g = self.group(f"step/{name}", title=_plain(first if short else name), kind="step", line=value.lineno,
                           about=f"{name} = {first}(...)" if first else f"{name} = ...")
            g.note = g.note or self.t.remark(value.end_lineno)
        self.walk(value, key, g, {})

    def thing(self, c: ast.Call, name: str | None, key: str, n: int) -> None:
        """One finished thing of a model, with all its settings: those that are written first, in the builder's own order."""
        op = c.func.id
        sig, own_words = _builder(op)
        given = dict(zip((p.name for p in sig.params), c.args, strict=False)) | {k.arg: k.value for k in c.keywords if k.arg}
        own = given.get("name")
        part = own.value if isinstance(own, ast.Constant) and isinstance(own.value, str) else name or f"{op}_{n + 1}"
        g = self.group(f"thing/{part}", title=_plain(part), kind="thing", line=c.lineno, about=f"{op}(...)")
        g.note = g.note or self.t.remark(c.end_lineno) or ("" if part.startswith(op) else _plain(op))
        for p in sig.params:
            at, unit = f"{key}/{op}{f'~{n + 1}' if n else ''}/{p.name}", own_words[p.name].unit
            label = _plain(p.name) + (f" ({unit})" if unit not in ("", "count", "share", "factor", "any") else "")
            before = len(g.settings)
            if p.name in given:
                self.value(given[p.name], at, label, p.name, p, op, g, False)
            elif p.default is not None:
                self.missing(c, at, p, g, label)
            for s in g.settings[before:]:                       # the whole range is of use: it was chosen by hand
                if s.kind in ("number", "whole") and p.name != "seed":
                    s.lo, s.hi = p.lo, p.hi

    def _calls(self, n: ast.AST, out: list) -> None:
        if isinstance(n, ast.Call):
            out.append(n)
        for c in ast.iter_child_nodes(n):
            if not isinstance(c, OWN_CODE):
                self._calls(c, out)

    @staticmethod
    def _name(c: ast.Call) -> str:
        return c.func.id if isinstance(c.func, ast.Name) else c.func.attr if isinstance(c.func, ast.Attribute) else ""

    def walk(self, n: ast.AST, path: str, g: Group, count: dict) -> None:
        """Every call below n, in the order they are written."""
        if isinstance(n, OWN_CODE):
            return
        if isinstance(n, ast.Call):
            fname = self._name(n)
            count[fname] = count.get(fname, 0) + 1
            at = f"{path}/{fname}" + (f"~{count[fname]}" if count[fname] > 1 else "")
            if fname == "layer":
                g, at, count = self.layer(n, at)
            self.call(n, fname, at, g)
        for c in ast.iter_child_nodes(n):
            self.walk(c, path if not isinstance(n, ast.Call) or self._name(n) != "layer" else at, g, count)

    def layer(self, c: ast.Call, at: str) -> tuple[Group, str, dict]:
        name = next((a.value for a in [*c.args[:1], *(k.value for k in c.keywords if k.arg == "name")]
                     if isinstance(a, ast.Constant) and isinstance(a.value, str)), None) or at
        key = f"layer/{name}"
        g = self.group(key, title=_plain(name), kind="layer", line=c.lineno, about="layer")
        g.note = g.note or self.t.remark(c.end_lineno)
        return g, key, {}

    def call(self, c: ast.Call, fname: str, at: str, g: Group) -> None:
        sig = self.sig(fname)
        if sig is None:
            return
        method = isinstance(c.func, ast.Attribute)
        order = {"layer": ["name", "surface", "mask", "height", "opacity", "blend_albedo", "small"]}.get(fname) or sig.positional_order
        given = dict(zip(order[1:] if method else order, c.args, strict=False)) | {k.arg: k.value for k in c.keywords if k.arg}
        params = {p.name: p for p in sig.params}
        fine = sig.category in FINE and fname not in MODES
        tool = "" if fname in ("surface", "layer", "material") or g.title.lower() == _plain(fname).lower() else _plain(fname)
        label = lambda name: f"{tool}: {_plain(name).lower()}" if tool else _plain(name)  # noqa: E731
        for name, v in given.items():
            if name in HIDDEN:
                continue
            self.value(v, f"{at}/{name}", label(name), name, params.get(name), fname, g, fine)
        if fname == "layer":
            op = next((s for s in g.settings if s.id == f"{at}/opacity"), None)
            if op is None and "opacity" not in given:
                op = self.missing(c, at, params["opacity"], g, "Strength")
            if op is not None:
                op.label, op.doc = "Strength", "how strongly this layer shows"
                g.on = op.value != 0
            elif g.on is None:
                g.on = True
            return
        if fname == "surface" or c.args and any(isinstance(a, ast.Starred) for a in c.args) or any(k.arg is None for k in c.keywords):
            return
        for p in sig.params:                                    # settings the recipe leaves at their standard value
            if p.name not in given and p.kind in ("Float", "Int", "Length", "Bool", "Enum") and p.default is not None and p.name not in HIDDEN:
                self.missing(c, at, p, g, label(p.name), fine)

    def missing(self, c: ast.Call, at: str, p, g: Group, label: str, fine: bool = False) -> Setting:
        kind = {"Int": "whole", "Seed": "whole", "Bool": "switch", "Enum": "choice"}.get(p.kind, "number")
        end = self.t.span(c)[1] - 1                             # the closing bracket
        last = max((self.t.span(a)[1] for a in [*c.args, *(k.value for k in c.keywords)]), default=None)
        between = self.t.text[last:end] if last is not None else ""
        where = (last, f", {p.name}=") if last is not None and "," not in between.split("#")[0] else (end, f"{p.name}=") if last is None else (
            last + between.index(",") + 1, f" {p.name}=")
        lo, hi = (0, 99) if p.kind == "Seed" else _slider(p.lo, p.hi, p.default) if kind in ("number", "whole") else (None, None)
        s = Setting(f"{at}/{p.name}", label, kind, p.default, None, p.doc or "", lo, hi, tuple(p.choices or ()), c.lineno, where, fine)
        g.settings.append(s)
        return s

    def value(self, v: ast.AST, at: str, label: str, name: str, p, fname: str, g: Group, fine: bool) -> None:
        """One argument: a plain value, or a list of them."""
        add = lambda kind, val, node, sub="", sublabel="", **kw: g.settings.append(  # noqa: E731
            Setting(at + sub, label + sublabel, kind, val, self.t.span(node), (p.doc if p else "") or "", line=node.lineno, **{"fine": fine, **kw}))
        col, num = _colour(v), _number(v)
        if col is not None:
            other = {"a": " 1", "b": " 2"}.get(name) if fname in ("mix", "blend") else None
            add("colour", col, v, fine=False)
            g.settings[-1].label = "Colour" + other if other else label if name != "albedo" else "Colour"
        elif isinstance(v, ast.Constant) and isinstance(v.value, bool):
            add("switch", v.value, v)
        elif isinstance(v, ast.Constant) and isinstance(v.value, str):
            if p is not None and p.choices and v.value in p.choices:
                add("choice", v.value, v, choices=tuple(p.choices))
        elif num is not None:
            if fname == "material" and name == "tile_size":
                add("number", num, v, lo=0.05, hi=max(4.0, 2.0 * num))
                g.settings[-1].doc = TILE_SIZE
                return
            if p is None and name not in SURFACE_RANGES:
                if fname not in MODES:
                    return
            lo, hi = SURFACE_RANGES.get(name, (None, None)) if p is None else (p.lo, p.hi)
            whole = p is not None and p.kind in ("Int", "Seed")
            lo, hi = _slider(lo, hi, num) if not (p is not None and p.kind == "Seed") else (0, 99)
            add("whole" if whole else "number", num, v, lo=lo, hi=hi)
        elif isinstance(v, (ast.Tuple, ast.List)):
            nums = [_number(e) for e in v.elts]
            if p is not None and nums and all(n is not None for n in nums) and len(nums) <= 3 and "Vec" in p.kind:
                parts = (" across", " down", "")
                for i, (e, n) in enumerate(zip(v.elts, nums, strict=True)):
                    lo, hi = _slider(p.lo if not isinstance(p.lo, (tuple, list)) else p.lo[i], p.hi if not isinstance(p.hi, (tuple, list)) else p.hi[i], n)
                    add("whole" if "Int" in p.kind else "number", n, e, f"/{i}", parts[i] if len(nums) == 2 else f" {i + 1}", lo=lo, hi=hi)
                return
            k = 0
            for e in v.elts:                                    # colours=["#..", ..] and [(0.3, "#.."), ..]
                for x in (e.elts if isinstance(e, ast.Tuple) else [e]):
                    if (c := _colour(x)) is not None:
                        k += 1
                        add("colour", c, x, f"/{k}", f" {k}", fine=False)
                        g.settings[-1].label = f"Colour {k}"


def read(text: str, registry=None) -> list[Group]:
    """Every value of a recipe that can be changed by hand; [] when the text cannot be parsed."""
    if registry is None:
        from patina.core.registry import get_registry

        registry = get_registry()
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    groups = _Reader(text, registry).module(tree)
    rank = {"own": 0, "material": 1, "layer": 2, "step": 3, "thing": 4}
    return sorted(groups, key=lambda g: rank[g.kind])


# --------------------------------------------------------------------------- writing


class CannotChange(Exception):
    """The value is not there (any more), or the new one does not fit."""


def written(kind: str, v: Any, old: str = "") -> str:
    """A value the way it stands in a recipe."""
    if kind == "colour":
        if not isinstance(v, str) or not HEX.match(v):
            raise CannotChange(f"{v!r} is not a colour like #8f6a55")
        q = "'" if old.startswith("'") else '"'
        return q + v.lower() + q
    if kind == "switch":
        return "True" if v else "False"
    if kind == "choice":
        q = "'" if old.startswith("'") else '"'
        return q + str(v) + q
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise CannotChange(f"{v!r} is not a number") from None
    if x != x or abs(x) > 1e9:
        raise CannotChange(f"{v!r} is not a number that fits")
    if kind == "whole":
        return str(round(x))
    if x == 0:
        return "0"
    digits = max(0, 4 - len(str(int(abs(x))))) if abs(x) >= 1 else next(i for i in range(1, 12) if abs(x) * 10**i >= 1) + 3
    s = f"{x:.{min(digits, 9)}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def apply(text: str, changes: dict[str, Any], registry=None) -> str:
    """The recipe with new values. changes: {id of a setting: value}."""
    known = {s.id: s for g in read(text, registry) for s in g.settings}
    edits, inserts = [], {}
    for sid, v in changes.items():
        s = known.get(sid)
        if s is None:
            raise CannotChange("this value is no longer in the recipe")
        if s.kind == "choice" and v not in s.choices:
            raise CannotChange(f"{v!r} is not one of {', '.join(s.choices)}")
        if v == s.value:
            continue
        if s.span is not None:
            edits.append((*s.span, written(s.kind, v, text[s.span[0]:s.span[1]])))
        else:
            at, before = s.insert
            inserts.setdefault(at, []).append(before + written(s.kind, v))
    for at, parts in inserts.items():
        edits.append((at, at, (parts[0] + "".join(p if p.startswith(",") else "," + p for p in parts[1:]))))
    for a, b, new in sorted(edits, reverse=True):
        text = text[:a] + new + text[b:]
    return text


def values(text: str, registry=None) -> dict[str, tuple[str, Any]]:
    """{id: (what it is called on the page, its value)}"""
    return {s.id: (s.label if s.id.startswith("own/") else f"{g.title}, {s.label.lower()}", s.value) for g in read(text, registry) for s in g.settings}


def base_group(text: str) -> str:
    """The group with the values of what lies under all layers."""
    try:
        calls = [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "material"]
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return "material"
    base = next((k.value for c in calls for k in c.keywords if k.arg == "base"), None)
    return f"step/{base.id}" if isinstance(base, ast.Name) else "material"


def changes(old: str, new: str, registry=None) -> list[str]:
    """What is different, in words: ``Wear: 0.45 → 0.6``."""
    if old == new:
        return []
    get = lambda t: {s.id: (g.title, s) for g in read(t, registry) for s in g.settings}  # noqa: E731
    a, b, out = get(old), get(new), []
    if a and b:
        show = lambda v: ("on" if v else "off") if isinstance(v, bool) else str(v)  # noqa: E731
        for k in b:
            if k in a and a[k][1].value != b[k][1].value:
                name = b[k][1].label if k.startswith("own/") else f"{b[k][0]}, {b[k][1].label.lower()}"
                out.append(f"{name}: {show(a[k][1].value)} → {show(b[k][1].value)}")
        steps = lambda t: {g.id: g.title for g in read(t, registry)}  # noqa: E731
        was, now = steps(old), steps(new)
        out += [f"new: {now[k]}" for k in now if k not in was] + [f"gone: {was[k]}" for k in was if k not in now]
    if not out:
        import difflib

        n = sum(1 for x in difflib.ndiff(old.splitlines(), new.splitlines()) if x[:2] == "+ ")
        out = [f"{n} line{'s' if n != 1 else ''} rewritten"] if n else ["lines removed"]
    return out
