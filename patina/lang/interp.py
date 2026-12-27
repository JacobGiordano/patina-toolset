"""Whitelist interpreter and compiler: recipe AST -> symbolic values -> flat JSON IR (internals 1).

Two steps, both in the "names, types and values" stage (internals 8.2), so all their diagnostics are
collected in one pass:

1. `Interp` walks the whitelisted AST and builds a DAG of symbolic values (`Node`, `Out`, constants).
   Calls are checked against node signatures (unknown names and parameters, types, ranges). `def`
   macros expand inline here. Values that read `below` or `mask_of()` carry a dependency marker.
2. `Lowerer` emits IR node records in topological order. A value with a stack dependency is emitted
   once per layer that uses it, with `below` bound to the stack under that layer; anywhere else it is
   E207 / E208. Values without such dependencies are emitted once and shared.

Nothing in a recipe is ever executed as Python.
"""

from __future__ import annotations

import ast
import math
import random
from collections import ChainMap, Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from patina.core.diagnostics import Diagnostic, Related, Span, has_errors
from patina.lang import ir as irmod
from patina.lang.parser import Parsed, Source, parse
from patina.lang.pixel import kind_of
from patina.lang.plain import MATH_VALUES, PlainPython, Stop
from patina.lang.sig import (
    FIELD_HEIGHT, HEIGHT_MODES, HEIGHT_RANGE_MAX, OPTIONAL_HEIGHT, RAGGED_WITH_COVERS, TILE_SIZE_RANGE, PENDING, STACK_CHANNELS, SURFACE_CHANNELS, ParamSig, Sig, fmt_default,
    concept_hint, like_inputs, like_type, merged_sig, pretty_type, sig_from_decl, suggest, type_members,
)

BELOW = "below"
FIXED_NAMES = frozenset({"below", "use"})     # cannot be assigned
LAYER = "layer"
U32_MAX = 2**32 - 1

# Compile budgets (internals 8.1 E217). A recipe over any of them is refused, never slow.
MAX_SOURCE_BYTES = 8 * 1024 * 1024   # recipe text, UTF-8
MAX_NODES = 10_000              # symbolic nodes built by Interp, and IR records emitted by Lowerer
MAX_EXPANSIONS = 10_000         # def calls expanded inline
MAX_INT = 2**53                 # whole numbers beyond this lose precision as floats


class TooBig(Exception):
    """A compile budget was exceeded; compile_recipe turns it into one E217."""

    def __init__(self, what: str, limit: int, loc: "Loc | None" = None):
        super().__init__(what)
        self.what, self.limit, self.loc = what, limit, loc

# --------------------------------------------------------------------------- symbolic values


@dataclass(frozen=True)
class Loc:
    """Where a value was made: the top-level span, the span inside a macro body, macro notes."""

    src: Span
    via: Span | None = None
    related: tuple[Related, ...] = ()


class Val:
    deps: frozenset = frozenset()


@dataclass(eq=False)
class Const(Val):
    value: Any  # int, float, bool, str or None
    loc: Loc


@dataclass(eq=False)
class Seq(Val):
    items: list
    loc: Loc
    spans: list = field(default_factory=list)


@dataclass(eq=False)
class Node(Val):
    sig: Sig
    inputs: dict
    params: dict
    loc: Loc
    out_types: dict
    deps: frozenset = frozenset()
    extra: dict = field(default_factory=dict)

    @property
    def default_output(self) -> str:
        return self.sig.default_output if self.sig.default_output in self.out_types else next(iter(self.out_types))


@dataclass(eq=False)
class Out(Val):
    node: Node
    output: str

    @property
    def deps(self):  # type: ignore[override]
        return self.node.deps


@dataclass(eq=False)
class BelowStack(Val):
    loc: Loc


@dataclass(eq=False)
class BelowRef(Val):
    channel: str
    loc: Loc
    deps: frozenset = frozenset({BELOW})


@dataclass(eq=False)
class LayerRef(Val):
    kind: str  # "mask" or "alpha"
    name: str
    loc: Loc
    deps: frozenset = frozenset({LAYER})


@dataclass(eq=False)
class Macro(Val):
    fdef: ast.FunctionDef
    defaults: list
    name: str


@dataclass(eq=False)
class PixelDef(Val):
    """A @pixel or @helper function (patina/lang/pixel.py)."""

    fdef: ast.FunctionDef
    defaults: list
    name: str
    word: str
    options: dict


@dataclass(eq=False)
class HeightMode(Val):
    mode: str
    params: dict
    loc: Loc
    maps: dict = field(default_factory=dict)      # layer input -> Gray field: level, scale, thickness, depth from a map


class Poison(Val):
    """A value whose construction already reported an error; consumers stay silent."""


POISON = Poison()
_BAD = object()

FIELD_VALS = (Out, BelowRef, LayerRef)
GRID_NODES = ("tiles", "planks", "hex", "ashlar")   # grid.pick(...) / grid.cell(...)


def field_type(v: Val) -> str:
    if isinstance(v, Out):
        return v.node.out_types[v.output]
    if isinstance(v, BelowRef):
        return STACK_CHANNELS[v.channel]
    if isinstance(v, LayerRef):
        return "Gray"
    raise TypeError(v)


def _is_num(v: Val) -> bool:
    return isinstance(v, Const) and isinstance(v.value, (int, float)) and not isinstance(v.value, bool)


def _plain(v: Val):
    """a list of the recipe as Python lists and numbers; None for whatever else is in it"""
    return [_plain(c) for c in v.items] if isinstance(v, Seq) else v.value if isinstance(v, Const) else None


def _describe(v: Val) -> str:
    if isinstance(v, Const):
        if v.value is None:
            return "None"
        if isinstance(v.value, bool):
            return "a boolean"
        if isinstance(v.value, (int, float)):
            return "a number"
        if irmod.is_hex_colour(v.value):
            return "a colour"
        return f"the string \"{v.value}\""
    if isinstance(v, Seq):
        return "a list"
    if isinstance(v, Macro):
        return f"the def '{v.name}'"
    if isinstance(v, BelowStack):
        return "the stack 'below'"
    if isinstance(v, HeightMode):
        return f"the height mode {v.mode}()"
    if isinstance(v, Node):
        return f"a {v.out_types[v.default_output]} field"
    if isinstance(v, FIELD_VALS):
        return f"a {field_type(v)} field"
    return "a value"


_TYPE_HINTS = {
    ("Gray", "Color"): "turn a colour into gray with grayscale(x)",
    ("Color", "Gray"): "colour a gray field with ramp(x, [\"#...\", \"#...\"]) or mix(\"#...\", \"#...\", x)",
    ("Gray", "Id"): "turn ids into values with tile_random(x)",
    ("Color", "Id"): "turn ids into colours with tile_random(x).color",
    ("Surface", "Gray"): "wrap channels in surface(albedo=..., roughness=..., height=...)",
    ("Surface", "Color"): "wrap channels in surface(albedo=..., roughness=..., height=...)",
}

# --------------------------------------------------------------------------- interpreter


@dataclass
class Frame:
    name: str
    call_span: Span


@dataclass
class Event:
    kind: str  # "bind", "expr", "material"
    name: str | None
    value: Val


class Interp(PlainPython):
    def __init__(self, parsed: Parsed, registry: Any):
        self.src: Source = parsed.source
        self.tree = parsed.tree
        self.registry = registry
        self.file = self.src.file
        self.diags: list[Diagnostic] = []
        self._seen: set = set()
        self.globals: dict[str, Val] = {}
        self.trace: list[Frame] = []
        self.events: list[Event] = []
        self.seed = 0
        self.wrap = True
        self.tile = "xy"     # material(tile="x"): a strip that repeats across only
        self.material: Node | None = None
        self.material_attempted = False
        self.below_refs: list[BelowRef] = []
        self.layer_refs: list[LayerRef] = []
        self.assigned_lines: dict[str, int] = {}
        self._sig_cache: dict[str, Sig | None] = {}
        self._unavailable: dict[str, list] = {}
        self.own: dict[str, dict] = {}                       # shaders of @pixel functions
        self._node_names = set(registry.names()) if registry is not None else set()
        self.n_nodes = 0
        self.n_expansions = 0
        self.random = random.Random(0)                       # random.uniform(...) in a recipe: the same numbers every time
        self.module_names: dict[str, str] = {}               # import random as rnd
        self.waiting: dict[str, ast.stmt] = {}               # names set exactly once, further down: worked out when first needed
        self.done: set[int] = set()
        self._args: dict[int, tuple] = {}

    # ------------------------------------------------------------------ helpers

    def sig(self, name: str) -> Sig | None:
        if name not in self._sig_cache:
            self._sig_cache[name] = merged_sig(name, self.registry)
        return self._sig_cache[name]

    def is_node_name(self, name: str) -> bool:
        return name in self._node_names or name in PENDING

    def span(self, node: ast.AST) -> Span:
        return self.src.span(node)

    def kw_span(self, k: ast.keyword) -> Span:
        line, col = k.lineno, self.src.col(k.lineno, k.col_offset)
        return (line, col, line, col + len(k.arg or ""))

    def loc(self, span: Span) -> Loc:
        if not self.trace:
            return Loc(span)
        related = []
        for i, fr in enumerate(self.trace):
            inner = self.trace[i + 1].call_span if i + 1 < len(self.trace) else span
            related.append(Related(f"inside def '{fr.name}'", self.file, inner))
        return Loc(self.trace[0].call_span, span, tuple(related))

    def err(self, code: str, where: Span | Loc, message: str, hint: str | None = None, data: dict | None = None):
        loc = where if isinstance(where, Loc) else self.loc(where)
        inner = loc.via or loc.src
        key = (code, message, inner)
        if key in self._seen:
            return
        self._seen.add(key)
        self.diags.append(Diagnostic(code, message, hint, self.file, loc.src, related=list(loc.related),
                                     data=data))

    def _later_hint(self, name: str, line: int) -> str | None:
        first = self.assigned_lines.get(name)
        if first is not None and first > line:
            return f"'{name}' is assigned on line {first}; move that line above this one"
        return None

    # ------------------------------------------------------------------ statements

    def run(self) -> None:
        for s in self.tree.body:
            if isinstance(s, ast.Assign):
                for t in s.targets:
                    for n in ([t] if isinstance(t, ast.Name) else getattr(t, "elts", [])):
                        if isinstance(n, ast.Name):
                            self.assigned_lines.setdefault(n.id, s.lineno)
            elif isinstance(s, ast.FunctionDef):
                self.assigned_lines.setdefault(s.name, s.lineno)
        stored = Counter(n.id for s in self.tree.body if not isinstance(s, ast.FunctionDef) for n in ast.walk(s)
                         if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
        for s in self.tree.body:
            if isinstance(s, ast.Assign) and all(isinstance(t, ast.Name) for t in s.targets):
                self.waiting.update({t.id: s for t in s.targets if stored[t.id] == 1 and t.id != "seed"})
            elif isinstance(s, ast.FunctionDef):
                self.waiting[s.name] = s
        for s in self.tree.body:
            if id(s) in self.done:
                continue
            self.done.add(id(s))
            try:
                self.stmt(s, self.globals, top=True)
            except RecursionError:
                self.trace.clear()
                self.err("E217", self.span(s), "this statement is nested too deeply to compile",
                         "split it into several lines, e.g. a = x + y, then b = a + z", {"limit": "nesting"})
        for name, uses in self._unavailable.items():
            first = uses[0]
            more = f" ({len(uses)} uses)" if len(uses) > 1 else ""
            self.err("E212", first, f"{name}() is not available yet{more}",
                     f"this patina has no {name} node: update patina, or build it from the tools `patina nodes` lists",
                     data={"node": name, "uses": len(uses)})

    def early(self, name: str) -> bool:
        """name is set further down: do that line now. False: it is not, or it is being worked out right now (it needs itself)."""
        s = self.waiting.get(name)
        if s is None or id(s) in self.done:
            return False
        self.done.add(id(s))
        trace, self.trace = self.trace, []
        try:
            self.stmt(s, self.globals, top=True)
        finally:
            self.trace = trace
        return name in self.globals

    def stmt(self, s: ast.stmt, scope, top: bool) -> None:
        if self.plain_stmt(s, scope, top):
            return
        if isinstance(s, ast.Assign):
            is_mat = isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Name) \
                and s.value.func.id == "material"
            value = self.eval(s.value, scope, allow_material=top and is_mat)
            t = s.targets[0]
            if isinstance(t, ast.Name):
                self.assign(t, value, scope, top)
            else:
                items = value.items if isinstance(value, Seq) else None
                if isinstance(value, Poison):
                    items = [POISON] * len(t.elts)
                if items is None or len(items) != len(t.elts):
                    got = f"{len(items)} values" if items is not None else _describe(value)
                    self.err("E106", self.span(s), f"cannot unpack {got} into {len(t.elts)} names",
                             "put a tuple with one value per name on the right: a, b = 1, 2")
                    items = [POISON] * len(t.elts)
                for n, v in zip(t.elts, items):
                    self.assign(n, v, scope, top)
        elif isinstance(s, ast.Expr):
            v = s.value
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                return
            is_mat = isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "material"
            value = self.eval(v, scope, allow_material=top and is_mat)
            if top and not (isinstance(value, Node) and value is self.material) and not (isinstance(value, Const) and value.value is None):
                self.events.append(Event("expr", None, value))
        elif isinstance(s, ast.FunctionDef):
            if s.name in FIXED_NAMES:
                self.err("E105", self.src.keyword_span(s, "def"), f"def '{s.name}' hides a word of the language",
                         f"pick another name, e.g. my_{s.name}")
            a = s.args
            defaults = [self.eval(d, scope) for d in a.defaults + [d for d in a.kw_defaults if d is not None]]
            word = kind_of(s)
            if word:
                d = s.decorator_list[0]
                scope[s.name] = PixelDef(s, defaults, s.name, word, {k.arg: (self.eval(k.value, scope), self.span(k.value)) for k in d.keywords} if isinstance(d, ast.Call) else {})
            else:
                scope[s.name] = Macro(s, defaults, s.name)

    def assign(self, t: ast.Name, value: Val, scope, top: bool) -> None:
        name = t.id
        span = self.span(t)
        if name == "seed":
            if not top or self.trace:
                self.err("E105", span, "'seed' can only be set at the top level",
                         "set the recipe seed once with seed = N at the top; pass seed=N to a node for its own stream")
                return
            if isinstance(value, Poison):
                return
            if not _is_num(value):
                self.err("E105", span, f"seed must be a whole number, got {_describe(value)}", "write seed = 42")
                return
            v = value.value
            if v != int(v):
                self.err("E206", value.loc, f"seed must be a whole number, got {fmt_default(v)}",
                         f"use {int(v)}")
                return
            if not 0 <= v <= U32_MAX:
                self.err("E205", value.loc, f"seed {int(v)} is outside 0 to {U32_MAX}", "use a seed from 0 to 4294967295")
                return
            self.seed = int(v)
            scope["seed"] = value
            return
        if name in FIXED_NAMES:                      # any other name is free: name(...) still calls the node
            self.err("E105", span, f"assigning to '{name}' hides a word of the language", f"pick another name, e.g. {name}_mask")
            return
        scope[name] = value
        if top:
            self.events.append(Event("bind", name, value))

    # ------------------------------------------------------------------ expressions

    def eval(self, e: ast.expr, scope, allow_material: bool = False, height_ctx: bool = False) -> Val:
        if isinstance(e, ast.Constant):
            v = e.value
            if isinstance(v, float) and not math.isfinite(v):
                self.err("E210", self.span(e), "this number is infinite", "write a finite number")
                return POISON
            if isinstance(v, int) and not isinstance(v, bool) and abs(v) > MAX_INT:
                self.err("E205", self.span(e), "this whole number is too large",
                         f"use a number from -{MAX_INT} to {MAX_INT}", {"max": MAX_INT})
                return POISON
            return Const(v, self.loc(self.span(e)))
        if isinstance(e, ast.Name):
            return self.name(e, scope)
        if isinstance(e, ast.Call):
            return self.call(e, scope, allow_material, height_ctx)
        if isinstance(e, ast.Attribute):
            return self.attribute(e, scope)
        got = self.plain_eval(e, scope)
        if got is not None:
            return got
        if isinstance(e, ast.UnaryOp):
            v = self.eval(e.operand, scope)
            if isinstance(e.op, ast.UAdd):
                return v
            return self.arith("neg", [v], self.span(e), [self.span(e.operand)])
        if isinstance(e, (ast.List, ast.Tuple)):
            return Seq([self.eval(x, scope) for x in e.elts], self.loc(self.span(e)), [self.span(x) for x in e.elts])
        return POISON  # unreachable after the whitelist

    def name(self, e: ast.Name, scope) -> Val:
        n = e.id
        if n == "below":
            return BelowStack(self.loc(self.span(e)))
        if n in scope:
            return scope[n]
        if n in self.globals or self.early(n):
            return self.globals[n]
        span = self.span(e)
        if n in ("pi", "tau"):
            return self.from_py(MATH_VALUES[n], span)
        if self.is_node_name(n) or n in ("mask_of", "alpha_of", "min", "max") or n in HEIGHT_MODES:
            self.err("E204", span, f"'{n}' is a node; call it: {n}(...)", self._sig_hint(n))
            return POISON
        hint = self._later_hint(n, e.lineno)
        if hint is None:
            cands = list(scope.keys()) + [k for k in self.globals if k not in scope]
            sug = suggest(n, cands)
            hint = f"did you mean '{sug[0]}'?" if sug else "assign it first: name = ..."
            data = {"name": n, "suggestions": sug}
        else:
            data = {"name": n}
        self.err("E201", span, f"unknown name '{n}'", hint, data)
        return POISON

    def _sig_hint(self, name: str) -> str | None:
        s = self.sig(name)
        if s is not None:
            return f"signature: {s.signature()}"
        if name in HEIGHT_MODES:
            return f"signature: {self._mode_sig(name)}"
        return None

    def _mode_sig(self, mode: str) -> str:
        return f"{mode}(" + ", ".join(f"{p.name}={fmt_default(p.default)}" for p in HEIGHT_MODES[mode]) + ")"

    def attribute(self, e: ast.Attribute, scope) -> Val:
        attr = e.attr
        span = self.span(e)
        if isinstance(e.value, ast.Name) and e.value.id not in scope and self.module_names.get(e.value.id, e.value.id) == "math" and attr in MATH_VALUES:
            return self.from_py(MATH_VALUES[attr], span)
        base = self.eval(e.value, scope)
        if attr in ("r", "g", "b") and (isinstance(base, FIELD_VALS) or isinstance(base, Node) and attr not in base.out_types
                                        and base.sig.name not in ("surface", "layer", "material")):
            got = self.channel(base, attr, span)
            if got is not None:
                return got
        if isinstance(base, Poison):
            return POISON
        if isinstance(base, BelowStack):
            if attr in STACK_CHANNELS:
                ref = BelowRef(attr, self.loc(span))
                self.below_refs.append(ref)
                return ref
            sug = suggest(attr, list(STACK_CHANNELS))
            self.err("E211", span, f"below has no channel '{attr}'",
                     (f"did you mean '{sug[0]}'? " if sug else "") + "channels: " + ", ".join(STACK_CHANNELS),
                     {"output": attr, "suggestions": sug})
            return POISON
        if isinstance(base, Node):
            if base.sig.name == "surface" and base.extra.get("scan") is not None and attr not in SURFACE_CHANNELS:
                return self.scan_attribute(base, attr, span)
            if base.sig.name == "surface" and attr in SURFACE_CHANNELS:
                if attr in base.inputs:
                    return base.inputs[attr]
                self.err("E211", span, f"this surface sets no {attr}",
                         f"add {attr}=... to the surface(...) call, or read a channel it sets: "
                         + ", ".join(base.inputs) if base.inputs else f"add {attr}=... to the surface(...) call")
                return POISON
            if base.sig.name == "layer":
                self.err("E102", span, "a layer has no readable outputs",
                         "read an earlier layer with mask_of(\"name\") or alpha_of(\"name\") inside a later layer")
                return POISON
            if attr in base.out_types:
                return Out(base, attr)
            if attr in ("x", "y") and base.out_types.get(base.default_output) == "Vec2":
                return self._vec2_component(Out(base, base.default_output), attr, span)
            if attr in ("x", "y", "z") and base.out_types.get(base.default_output) == "Vec3":
                return self._vec_component(Out(base, base.default_output), attr, span, "split_vec3")
            outs = list(base.out_types)
            sug = suggest(attr, outs)
            self.err("E211", span, f"{base.sig.name}() has no output '{attr}'",
                     (f"did you mean '{sug[0]}'? " if sug else "") + "outputs: " + ", ".join(outs),
                     {"output": attr, "outputs": outs, "suggestions": sug})
            return POISON
        if isinstance(base, Out) and attr in ("x", "y") and field_type(base) == "Vec2":
            return self._vec2_component(base, attr, span)
        if isinstance(base, Out) and attr in ("x", "y", "z") and field_type(base) == "Vec3":
            return self._vec_component(base, attr, span, "split_vec3")
        if isinstance(base, Out):
            if field_type(base) == "Vec2":
                self.err("E211", span, f"a Vec2 field has no component '{attr}'",
                         "its components are .x and .y", {"output": attr, "outputs": ["x", "y"]})
                return POISON
            if field_type(base) == "Vec3":
                self.err("E211", span, f"a Vec3 field has no component '{attr}'",
                         "its components are .x, .y and .z", {"output": attr, "outputs": ["x", "y", "z"]})
                return POISON
            src = ast.unparse(e.value)
            if self.is_node_name(attr):
                hint = f"to apply the node {attr}, call it: {src}.{attr}(...)"
            else:
                hint = (f"a {field_type(base) or 'single'} field has no named outputs or components "
                        "(.x/.y are on Vec2 fields, .x/.y/.z on Vec3); to apply a node, call it: "
                        f"{src}.levels(...)")
            self.err("E102", span, f"'{src}' is a single field and has no attribute '{attr}'", hint)
            return POISON
        self.err("E102", span, f"attribute access on {_describe(base)} is not allowed",
                 "attributes are for named outputs (x.height) and method chains (x.levels(...))")
        return POISON

    def _vec2_component(self, v: Out, attr: str, span: Span) -> Val:
        """v.x / v.y on a Vec2 field: sugar for split_vec2(v).x / .y."""
        return self._vec_component(v, attr, span, "split_vec2")

    def _vec_component(self, v: Out, attr: str, span: Span, splitter: str) -> Val:
        """v.x / v.y (Vec2) and v.x / v.y / v.z (Vec3): sugar for split_vec2(v).x, split_vec3(v).z, ..."""
        sig = self.sig(splitter)
        if sig is None:
            self.err("E201", span, f"{splitter} is not available", None)
            return POISON
        self._unavailable_use(sig, span)
        return Out(self.make_node(sig, {"v": v}, {}, span), attr)

    # ------------------------------------------------------------------ calls

    def call(self, c: ast.Call, scope, allow_material: bool, height_ctx: bool) -> Val:
        span = self.span(c)
        named = c.func.id if isinstance(c.func, ast.Name) else c.func.attr
        if named not in scope and named not in self.globals:
            self.early(named)
        if not isinstance(scope.get(named, self.globals.get(named)), Macro):
            got = self.plain_call(c, scope, span)
            if got is not None:
                return got
        receiver: tuple[Val, Span] | None = None
        if isinstance(c.func, ast.Attribute):
            fname = c.func.attr
            fspan = self.span(c.func)
            receiver = (self.eval(c.func.value, scope), self.span(c.func.value))
        else:
            fname = c.func.id
            fspan = self.span(c.func)

        callee = scope.get(fname, self.globals.get(fname))
        known = self.sig(fname) is not None or fname in ("mask_of", "alpha_of", "min", "max", "pick", "cell") or fname in HEIGHT_MODES
        if known and (not isinstance(callee, Macro) or any(fr.name == fname for fr in self.trace)):
            callee = None                                   # a name may be the same as a node's; in its own def, name(...) is the node
        if isinstance(callee, PixelDef):
            pos, kws = self._eval_args(c, scope)
            return self.own_call(callee, pos, kws, span, fspan)
        if callee is not None and not isinstance(callee, Macro):
            self._eval_args(c, scope)
            self.err("E204", fspan, f"'{fname}' is {_describe(callee)}, not a node or def",
                     "only nodes and defs can be called")
            return POISON

        if isinstance(callee, Macro):
            pos, kws = self._eval_args(c, scope)
            if receiver:
                pos.insert(0, receiver)
            return self.call_macro(callee, pos, kws, span)

        if (fname in ("pick", "cell") and receiver is not None and isinstance(receiver[0], Node)
                and receiver[0].sig.name in GRID_NODES):
            pos, kws = self._eval_args(c, scope)
            return self.grid_pick(fname, receiver[0], pos, kws, span, fspan)

        if fname in ("mask_of", "alpha_of"):
            pos, kws = self._eval_args(c, scope)
            return self.layer_ref(fname, pos, kws, span, fspan)

        mode_kw = any(k.arg in {p.name for p in HEIGHT_MODES.get(fname, ())} for k in c.keywords)
        if fname in HEIGHT_MODES and (height_ctx or self.sig(fname) is None or mode_kw
                                      or (receiver is None and not c.args and not c.keywords)):
            pos, kws = self._eval_args(c, scope)
            if not height_ctx and receiver is not None:
                self.err("E214", fspan, f"the height mode {fname}(...) only goes in layer(..., height={fname}(...))",
                         "inside layer(...) write height=" + self._mode_sig(fname)
                         + ("; for arithmetic use a + b" if fname == "add" else ""))
                return POISON
            # outside layer(height=...) a height mode is a value that can be named
            # (flush = replace(level=0.5, scale=0), then height=flush); using it as a field is E214
            if receiver:
                pos.insert(0, receiver)
            return self.height_mode(fname, pos, kws, span)

        if fname in ("min", "max"):
            pos, kws = self._eval_args(c, scope)
            if receiver:
                pos.insert(0, receiver)
            if kws or len(pos) < 2:
                self.err("E213", span, f"{fname}() takes two or more values and no keywords", f"write {fname}(a, b)")
                return POISON
            acc, acc_span = pos[0]
            for v, vs in pos[1:]:
                acc = self.arith(fname, [acc, v], span, [acc_span, vs])
                acc_span = span
            return acc

        sig = self.sig(fname)
        if sig is None and fname in ("rgb", "color", "vec3") and receiver is None:
            return self.rgb_call(fname, *self._eval_args(c, scope), span, fspan)
        if sig is None:
            self._eval_args(c, scope)
            cands = sorted(self._node_names | {k for k, v in {**self.globals, **dict(scope)}.items()
                                               if isinstance(v, Macro)}
                           | {"mask_of", "alpha_of", "min", "max", "surface", "layer", "material"})
            concept = concept_hint(fname)
            sug = concept[0] if concept else suggest(fname, cands)
            if concept:
                s = self.sig(sug[0])
                hint = f"there is no '{fname}' node: {concept[1]}" + (f". signature: {s.signature()}" if s else "")
            elif sug:
                s = self.sig(sug[0])
                hint = f"did you mean '{sug[0]}'?" + (f" signature: {s.signature()}" if s else "")
            else:
                hint = "list the nodes with `patina nodes`"
            self.err("E201", fspan, f"unknown node '{fname}'", hint, {"name": fname, "suggestions": sug})
            return POISON

        if fname == "scan" and receiver is None:
            pos, kws = self._eval_args(c, scope)
            return self.scan_call(pos, kws, span, fspan, sig)
        if fname == "material":
            self.material_attempted = True
        if fname == "layer":
            return self.layer_call(c, scope, receiver, span, sig)
        pos, kws = self._eval_args(c, scope)
        if receiver:
            pos.insert(0, receiver)
        if fname == "material":
            return self.material_call(pos, kws, span, fspan, sig, allow_material)
        return self.node_call(sig, pos, kws, span, fspan)

    def grid_pick(self, fname: str, grid: Node, pos, kws, span: Span, fspan: Span) -> Val:
        """grid.pick(cells=[...], count=0, seed=0) and grid.cell(column, row) on a tiles, planks
        or hex result: pick_cells(grid.id, columns=, rows=, ...) with the grid's own size filled in."""
        sig = self.sig("pick_cells")
        if sig is None:
            self.err("E201", fspan, "pick_cells is not available", None)
            return POISON
        cols, rows = (int(x) for x in grid.params.get("count", (1, 1)))
        if grid.sig.name == "hex":
            rows += rows & 1
        if fname == "cell":
            bound, ok = self.bind("cell", ["column", "row"], pos, kws, span, "grid.cell(column, row)", fspan)
            if not ok:
                return POISON
            if set(bound) != {"column", "row"}:
                self.err("E203", fspan, "cell(): give the column and the row",
                         "grid.cell(column, row), both counted from 0 at the top-left cell")
                return POISON
            item = Seq([bound["column"][0], bound["row"][0]], self.loc(span),
                       [bound["column"][1], bound["row"][1]])
            kws = [("cells", Seq([item], self.loc(span), [span]), span, span)]
            pos = []
        else:
            if pos:
                self.err("E213", pos[0][1], "pick() takes keywords only",
                         "grid.pick(cells=[(4, 9)]) or grid.pick(count=3, seed=2)")
                return POISON
            bad = [k for k in kws if k[0] not in ("cells", "count", "seed")]
            if bad:
                name, _v, _vs, kspan = bad[0]
                sug = suggest(name, ["cells", "count", "seed"])
                self.err("E202", kspan, f"pick(): unknown parameter '{name}'",
                         (f"did you mean '{sug[0]}'? " if sug else "") + "signature: pick(cells=[], count=0, seed=0)",
                         {"param": name, "suggestions": sug})
                return POISON
        for name, v, vspan, _k in kws:
            if name != "cells" or not isinstance(v, Seq):
                continue
            for item, s in zip(v.items, v.spans or [vspan] * len(v.items)):
                if (isinstance(item, Seq) and len(item.items) == 2 and all(_is_num(x) for x in item.items)):
                    c, r = (x.value for x in item.items)
                    if not (0 <= c < cols and 0 <= r < rows):
                        self.err("E205", s, f"{fname}(): cell ({fmt_default(c)}, {fmt_default(r)}) is outside "
                                 f"the {grid.sig.name} grid of {cols} columns x {rows} rows",
                                 f"columns run 0 to {cols - 1}, rows 0 to {rows - 1}, from the top-left cell",
                                 {"param": "cells"})
                        return POISON
        idv = Out(grid, "id")
        return self.node_call(sig, [(idv, span)],
                              [("columns", Const(cols, self.loc(span)), span, span),
                               ("rows", Const(rows, self.loc(span)), span, span)] + list(kws), span, fspan)

    def _eval_args(self, c: ast.Call, scope, height_kw: bool = False):
        if id(c) in self._args and not height_kw:
            return self._args.pop(id(c))
        pos = []
        for a in c.args:
            if isinstance(a, ast.Starred):
                pos += [(v, self.span(a)) for v in self.items(self.eval(a.value, scope), self.span(a)) or []]
            else:
                pos.append((self.eval(a, scope), self.span(a)))
        kws = [(k.arg, self.eval(k.value, scope, height_ctx=height_kw and k.arg == "height"),
                self.span(k.value), self.kw_span(k)) for k in c.keywords]
        return pos, kws

    def bind(self, fname: str, order: list[str], pos, kws, span: Span, signature: str, fspan: Span):
        """Map positional and keyword arguments onto parameter names. Returns (bound, ok)."""
        bound: dict[str, tuple[Val, Span]] = {}
        ok = True
        if len(pos) > len(order):
            extra_span = pos[len(order)][1]
            self.err("E213", extra_span, f"{fname}() takes at most {len(order)} positional arguments, got {len(pos)}",
                     f"signature: {signature}")
            ok = False
        for name, (v, s) in zip(order, pos):
            bound[name] = (v, s)
        for name, v, vspan, kspan in kws:
            if name in bound:
                self.err("E213", kspan, f"{fname}(): argument '{name}' is given twice",
                         "give it once, either by position or by name")
                ok = False
            elif name not in order:
                sug = suggest(name, order)
                hint = (f"did you mean '{sug[0]}'? " if sug else "") + f"signature: {signature}"
                self.err("E202", kspan, f"{fname}(): unknown parameter '{name}'", hint,
                         {"param": name, "suggestions": sug})
                ok = False
            else:
                bound[name] = (v, vspan)
        return bound, ok

    def _unavailable_use(self, sig: Sig, fspan: Span) -> None:
        if not sig.available:
            self._unavailable.setdefault(sig.name, []).append(self.loc(fspan))

    def node_call(self, sig: Sig, pos, kws, span: Span, fspan: Span) -> Val:
        if sig.name == "smoothstep" and len(pos) == 3 and [isinstance(v[0], Const) for v in pos] == [True, True, False]:
            pos = [pos[2], *pos[:2]]                                # smoothstep(lo, hi, x), the order of the shader languages
        bound, ok = self.bind(sig.name, sig.positional_order, pos, kws, span, sig.signature(), fspan)
        power = bound.get("exponent", (None,))[0] if sig.name == "pow" and ok and "x" in bound else None
        if isinstance(power, Const) and isinstance(power.value, (int, float)) and power.value < 0:      # x ** -k = 1 / x ** k, finite where x is 0
            up = self.node_call(sig, [bound["x"], (Const(-power.value, power.loc), span)], {}, span, fspan)
            if up is POISON:
                return POISON
            up = self.arith("max", [up, Const(1e-4, power.loc)], span, [span, span])
            return self.arith("div", [Const(1.0, power.loc), up], span, [span, span])
        inputs: dict[str, Val] = {}
        params: dict[str, Any] = {}
        for name, ftype in sig.inputs:
            if name not in bound:
                self.err("E203", fspan, f"{sig.name}(): missing input '{name}'", f"signature: {sig.signature()}")
                ok = False
                continue
            v = self.to_field(bound[name][0], ftype, f"{sig.name}(): input '{name}'", bound[name][1],
                              is_mask=name == "mask")
            if v is POISON:
                ok = False
            else:
                inputs[name] = v
        for name, ftype in sig.optional_inputs:
            if name not in bound or (isinstance(bound[name][0], Const) and bound[name][0].value is None):
                continue
            v = self.to_field(bound[name][0], ftype, f"{sig.name}(): input '{name}'", bound[name][1],
                              is_mask=name == "mask" or (sig.name == "surface" and name == "opacity"))
            if v is POISON:
                ok = False
            else:
                inputs[name] = v
        for p in sig.params:
            if p.name in bound:
                v = self.coerce_param(sig.name, p, *bound[p.name])
            elif p.required:
                self.err("E203", fspan, f"{sig.name}(): missing argument '{p.name}'", f"signature: {sig.signature()}")
                v = _BAD
            else:
                v = default_json(p)
            if v is _BAD:
                ok = False
            else:
                params[p.name] = v
        self._unavailable_use(sig, fspan)
        if not ok:
            return POISON
        out_types = self.resolve_like(sig, inputs, fspan)
        if out_types is None:
            return POISON
        return self.make_node(sig, inputs, params, span, out_types)

    def resolve_like(self, sig: Sig, inputs: dict, fspan: Span) -> dict | None:
        """Output types of this call: Like(x) outputs take the type of the bound input(s)."""
        out = {}
        for o, t in sig.outputs.items():
            names = like_inputs(t)
            if names is None:
                out[o] = t
                continue
            types = [field_type(inputs[n]) for n in names if n in inputs]
            r = like_type(types)
            if r is None:
                self.err("E204", fspan, f"{sig.name}(): cannot combine "
                         + " and ".join(sorted({x for x in types if x != "Gray"})) + " fields",
                         "give both inputs the same type; only Gray mixes with another type",
                         {"types": types})
                return None
            out[o] = r
        return out

    def make_node(self, sig: Sig, inputs: dict, params: dict, span: Span, out_types: dict | None = None,
                  extra: dict | None = None) -> Node:
        self._count_node(span)
        deps = frozenset().union(*[v.deps for v in inputs.values()]) if inputs else frozenset()
        return Node(sig, inputs, params, self.loc(span), dict(out_types or sig.outputs), deps, extra or {})

    # ------------------------------------------------------------------ fields and params

    def _count_node(self, where) -> None:
        self.n_nodes += 1
        if self.n_nodes > MAX_NODES:
            raise TooBig("nodes", MAX_NODES, where if isinstance(where, Loc) else self.loc(where))

    # ---- functions that run per pixel

    def _for_pixel(self, v: Val):
        """what a @pixel function sees of a value of the recipe"""
        from patina.lang import pixel

        if isinstance(v, Const) and isinstance(v.value, (int, float)):
            return ("number", float(v.value))
        if isinstance(v, Const) and isinstance(v.value, str) and pixel.HEX.match(v.value):
            return ("color", pixel.colour(v.value))
        if isinstance(v, Seq):
            return pixel.numbers_of([_plain(c) for c in v.items])
        if isinstance(v, Node) and v.sig.name not in ("layer", "material"):
            v = Out(v, v.default_output)
        if isinstance(v, FIELD_VALS):
            return ("field", field_type(v), v)
        if isinstance(v, (Macro, PixelDef)) and getattr(v, "word", "helper") == "helper":
            return ("helper", pixel.helper(v.fdef))
        return ("other", _describe(v))

    def own_call(self, f: PixelDef, pos, kws, span: Span, fspan: Span) -> Val:
        from patina.lang import pixel

        if f.word == "helper":
            self.err("E204", fspan, f"{f.name}() is a @helper: only @pixel functions call it", f"write @pixel(units=1) above def {f.name}(x, y, ...) to call it here")
            return POISON
        a = f.fdef.args
        names = [x.arg for x in a.posonlyargs + a.args][2:]
        extra = [x.arg for x in a.kwonlyargs]
        usual = dict(zip([x.arg for x in a.posonlyargs + a.args][::-1], f.defaults[:len(a.defaults)][::-1]))
        usual.update(zip([x.arg for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None], f.defaults[len(a.defaults):]))
        order = names + extra + ([] if "seed" in names + extra else ["seed"])
        place = [x.arg for x in a.posonlyargs + a.args][:2]
        bound, ok = self.bind(f.name, order, pos, kws, span, f"{f.name}({', '.join(order)}); the first two of the def, {' and '.join(place)}, are the place "
                                                             "and are filled in", fspan)
        if not ok or any(v is POISON for v, _ in bound.values()) or any(v is POISON for v, _ in f.options.values()):
            return POISON
        given = {}
        for n in names + extra:
            v = bound[n][0] if n in bound else usual.get(n)
            if v is None:
                self.err("E203", fspan, f"{f.name}(): missing input '{n}'", f"signature: {f.name}({', '.join(names + extra)}); x and y are filled in")
                return POISON
            given[n] = self._for_pixel(v)

        def find(name):
            if name not in self.globals:
                self.early(name)
            v = self.globals.get(name)
            if v is POISON:
                raise pixel.Broken
            return None if v is None else self._for_pixel(v)

        def part(name, attr):
            v = self.globals.get(name)
            return ("field", v.out_types[attr], Out(v, attr)) if isinstance(v, Node) and attr in v.out_types else None

        units, out = (f.options.get(k, (None, None))[0] for k in ("units", "out"))
        width = units.value if isinstance(units, Const) and isinstance(units.value, (int, float)) and units.value > 0 else 1.0 if units is None else None
        if width is None:
            self.err("E205", f.options["units"][1], "units is the width of the picture in x and y: a number above 0", "@pixel(units=128)")
            return POISON
        words = [w.value for w in out.items if isinstance(w, Const)] if isinstance(out, Seq) else str(out.value).replace(",", " ").split() if isinstance(out, Const) else None
        try:
            made = pixel.Translate(find, part).pixel(f.fdef, width, words, given)
            name = pixel.node_name(f.name, made.source)
            spec = {"wgsl": made.source, "inputs": made.inputs, "outputs": made.outputs}
            decl = pixel.declare(self.registry, name, spec)
        except pixel.Broken:
            return POISON
        except pixel.Bad as e:
            self.err(e.code, self.span(e.at) if hasattr(e.at, "lineno") else fspan, e.text, e.hint)
            return POISON
        self.own[name] = spec
        sig = self._sig_cache[name] = replace(sig_from_decl(decl), name=name)
        seed = [("seed", *bound["seed"], bound["seed"][1])] if "seed" in bound and "seed" not in names + extra else []
        sent = Seq([Const(v, self.loc(span)) for v in made.numbers], self.loc(span), [span] * len(made.numbers))
        return self.node_call(sig, [], [(k, v, span, span) for k, v in made.given.items()] + [("numbers", sent, span, span)] + seed, span, fspan)

    def rgb_call(self, fname: str, pos, kws, span: Span, fspan: Span) -> Val:
        """rgb(r, g, b): a colour from three numbers (linear light, above 1 to brighten; 0 to 255 as in a paint program if one is above 10) or three fields."""
        bound, ok = self.bind(fname, ["r", "g", "b"], pos, kws, span, f"{fname}(r, g, b)", fspan)
        if not ok:
            return POISON
        v = [bound[k] for k in "rgb" if k in bound]
        if len(v) == 1 and "r" in bound:
            v = v * 3
        if len(v) != 3:
            self.err("E203", fspan, f"{fname}() takes three values", 'rgb(0.4, 0.35, 0.3), or write the colour as "#rrggbb"')
            return POISON
        plain = [x.value for x, _ in v if isinstance(x, Const) and isinstance(x.value, (int, float)) and not isinstance(x.value, bool)]
        if len(plain) < 3:
            return self.node_call(self.sig("combine"), v, {}, span, fspan)
        if max(plain) > 10:
            return self.const_node("const_color", irmod.hex_to_linear("#" + "".join(f"{round(min(max(x, 0), 255)):02x}" for x in plain)), self.loc(span))
        return self.const_node("const_color", [float(x) for x in plain], self.loc(span))

    def const_node(self, kind: str, value, loc: Loc) -> Val:
        sig = self.sig(kind)
        self._unavailable_use(sig, loc.via or loc.src)
        self._count_node(loc)
        params = {p.name: default_json(p) for p in sig.params}
        p = next((q for q in sig.params if q.name == "value"), None)
        if p is not None and isinstance(value, (int, float)) and \
                ((p.lo is not None and value < p.lo) or (p.hi is not None and value > p.hi)):
            self.err("E205", loc, f"the constant {fmt_default(value)} is outside {fmt_default(p.lo)} to "
                     f"{fmt_default(p.hi)}", f"use a value from {fmt_default(p.lo)} to {fmt_default(p.hi)}",
                     {"param": "value", "value": value, "min": p.lo, "max": p.hi})
        params["value"] = value
        return Out(Node(sig, {}, params, loc, dict(sig.outputs)), sig.default_output)

    def to_field(self, v: Val, expected: str, where: str, span: Span, is_mask: bool = False) -> Val:
        if isinstance(v, Poison):
            return POISON
        if isinstance(v, Node):
            if v.sig.name == "layer":
                self.err("E214", span, "layer(...) can only be used in material(layers=[...])",
                         "put the layer into the layers list of material(...)")
                return POISON
            if v.sig.name == "material":
                self.err("E214", span, "material(...) cannot be used as a value",
                         "read a channel of it instead, e.g. m.albedo")
                return POISON
            v = Out(v, v.default_output)
        allowed = type_members(expected)
        shown = pretty_type(expected)
        if isinstance(v, FIELD_VALS):
            got = field_type(v)
            if expected == "Any" or got == "Any" or got in allowed:
                return v
            if got == "Color" and "Gray" in allowed and self.sig("grayscale") is not None:     # its brightness
                n = self.node_call(self.sig("grayscale"), [(v, span)], [], span, span)
                return Out(n, n.default_output) if isinstance(n, Node) else n
            if got == "Gray" and "Color" in allowed:                 # the same in all three channels
                return self.arith("mul", [v, Const("#ffffff", self.loc(span))], span, [span, span])
            hint = _TYPE_HINTS.get((allowed[0], got))
            self.err("E204", span, f"{where} expects {shown} but got {got}", hint,
                     {"expected": expected, "got": got})
            return POISON
        if isinstance(v, Const):
            val = v.value
            if val is None:
                self.err("E203", span, f"{where} needs a value, got None", None)
                return POISON
            if isinstance(val, bool):
                self.err("E204", span, f"{where} expects {shown} but got a boolean", "use a number from 0 to 1")
                return POISON
            if isinstance(val, (int, float)):
                if is_mask and not 0.0 <= val <= 1.0:
                    val = min(max(val, 0.0), 1.0)
                    self.err("W205", span, f"{where}: constant mask {fmt_default(v.value)} is outside 0 to 1: {fmt_default(val)} is used",
                             "masks run from 0 (hidden) to 1 (fully shown)", {"value": v.value, "used": val})
                if expected == "Any" or "Gray" in allowed:
                    return self.const_node("const_gray", float(val), v.loc)
                if "Color" in allowed:
                    return self.const_node("const_color", [float(val)] * 3, v.loc)
                self.err("E204", span, f"{where} expects {shown} but got a number", None,
                         {"expected": expected, "got": "Scalar"})
                return POISON
            if isinstance(val, str):
                if irmod.is_hex_colour(val):
                    if expected == "Any" or "Color" in allowed:
                        return self.const_node("const_color", irmod.hex_to_linear(val), v.loc)
                    if "Gray" in allowed:                            # its brightness
                        return self.const_node("const_gray", float(sum(a * b for a, b in zip(irmod.hex_to_linear(val), (0.2126, 0.7152, 0.0722)))), v.loc)
                    self.err("E204", span, f"{where} expects {shown} but got a colour",
                             "use a number from 0 to 1 for a gray value" if expected == "Gray" else None,
                             {"expected": expected, "got": "Color"})
                    return POISON
                if val.startswith("#"):
                    self.err("E205", span, f"'{val}' is not a colour", "write colours as \"#rrggbb\", e.g. \"#8f9296\"")
                    return POISON
        hint = None
        if isinstance(v, BelowStack):
            hint = "below is the material stack; read one channel, e.g. below.height"
        elif isinstance(v, Macro):
            hint = f"call it: {v.name}(...)"
        elif isinstance(v, Seq):
            hint = "lists only go to parameters that take several values"
        if isinstance(v, HeightMode):
            self.err("E214", span, f"the height mode {v.mode}(...) only goes in layer(..., height={v.mode}(...))",
                     "a height mode is not a field; it can be named (flush = replace(level=0.5, scale=0)) and "
                     "passed as layer(..., height=flush)")
            return POISON
        self.err("E204", span, f"{where} expects {shown} but got {_describe(v)}", hint, {"expected": expected})
        return POISON

    def coerce_param(self, fname: str, p: ParamSig, v: Val, span: Span):
        where = f"{fname}(): {p.name}"
        if isinstance(v, Poison):
            return _BAD
        if isinstance(v, (Node,) + FIELD_VALS):
            self.err("E204", span, f"{where} takes a fixed value, not a field",
                     "parameters are fixed per node; to vary something per texel, combine fields with "
                     "arithmetic or mix(a, b, mask)", {"param": p.name})
            return _BAD
        k = p.kind
        if k in ("Float", "Length", "Int", "Seed"):
            return self._number(where, p, v, span, integer=k in ("Int", "Seed"))
        if k == "Bool":
            if isinstance(v, Const) and isinstance(v.value, bool):
                return v.value
            self.err("E204", span, f"{where} takes True or False, got {_describe(v)}", None, {"param": p.name})
            return _BAD
        if k == "Enum":
            if isinstance(v, Const) and isinstance(v.value, str):
                if p.choices is None or v.value in p.choices:
                    return v.value
                sug = suggest(v.value, list(p.choices))
                self.err("E205", span, f"{where} has no choice \"{v.value}\"",
                         (f"did you mean \"{sug[0]}\"? " if sug else "") + "choices: "
                         + ", ".join(f'"{c}"' for c in p.choices),
                         {"param": p.name, "value": v.value, "choices": list(p.choices), "suggestions": sug})
                return _BAD
            choices = ", ".join(f'"{c}"' for c in p.choices or ())
            self.err("E204", span, f"{where} takes a name in quotes, got {_describe(v)}",
                     f"choices: {choices}" if choices else None, {"param": p.name})
            return _BAD
        if k in ("Vec2Param", "IntVec2Param", "Vec3Param"):
            n = 3 if k == "Vec3Param" else 2
            if isinstance(v, Seq) and len(v.items) == n:
                out = []
                for item in v.items:
                    r = self._number(where, p, item, span, integer=k == "IntVec2Param")
                    if r is _BAD:
                        return _BAD
                    out.append(r)
                return out
            ex = {"IntVec2Param": "(2, 2)", "Vec3Param": "(0, 0, 1)"}.get(k, "(0.5, 0.5)")
            what = "a triple" if n == 3 else "a pair"
            self.err("E204", span, f"{where} takes {what} like {ex}, got {_describe(v)}",
                     f"signature: {self.sig(fname).signature()}" if self.sig(fname) else None, {"param": p.name})
            return _BAD
        if k == "ColorParam":
            if isinstance(v, Const) and isinstance(v.value, str):
                if irmod.is_hex_colour(v.value):
                    return irmod.hex_to_linear(v.value)
                self.err("E205", span, f"{where} '{v.value}' is not a colour", "write colours as \"#rrggbb\"")
                return _BAD
            self.err("E204", span, f"{where} takes a colour like \"#8f9296\", got {_describe(v)}", None,
                     {"param": p.name})
            return _BAD
        if k == "Points":
            return self._points(where, p, v, span)
        if k == "Positions":
            return self._points(where, p, v, span, increasing=False)
        if k == "ColorStops":
            return self._stops(where, p, v, span)
        if k == "Cells":
            return self._cells(where, p, v, span)
        if k == "Parts":
            return self._parts(where, p, v, span)
        if k == "GridText":
            return self._grid(where, p, v, span)
        if k == "str":
            if isinstance(v, Const) and isinstance(v.value, str):
                return v.value
            self.err("E204", span, f"{where} takes a name in quotes, got {_describe(v)}", None, {"param": p.name})
            return _BAD
        # A parameter kind this compiler does not know yet: pass constants through as JSON.
        r = to_json_const(v)
        if r is _BAD:
            self.err("E204", span, f"{where} takes a constant, got {_describe(v)}", None, {"param": p.name})
        return r

    def _count_ok(self, where: str, p: ParamSig, n: int, what: str, span: Span) -> bool:
        lo, hi = p.min_len, p.max_len
        if (lo is not None and n < lo) or (hi is not None and n > hi):
            self.err("E205", span, f"{where} has {n} {what}; {lo} to {hi} are allowed", None,
                     {"param": p.name, "count": n, "min": lo, "max": hi})
            return False
        return True

    def _points(self, where: str, p: ParamSig, v: Val, span: Span, increasing: bool = True):
        """Control points: a list of (x, y) number pairs, x strictly increasing (IR [[x, y], ...]).
        increasing=False: positions in the tile (points(...)), any order."""
        ex = "[(0, 0), (0.5, 0.7), (1, 1)]" if increasing else "[(0.25, 0.45), (0.75, 0.45)]"
        if not isinstance(v, Seq):
            self.err("E204", span, f"{where} takes a list of (x, y) points like {ex}, got {_describe(v)}",
                     None, {"param": p.name})
            return _BAD
        out = []
        for item, s in zip(v.items, v.spans or [span] * len(v.items)):
            if not (isinstance(item, Seq) and len(item.items) == 2 and all(_is_num(c) for c in item.items)):
                self.err("E204", s, f"{where}: each point is a pair of numbers (x, y), got {_describe(item)}",
                         f"write points like {ex}", {"param": p.name})
                return _BAD
            x, y = (float(c.value) for c in item.items)
            if (p.lo is not None and min(x, y) < p.lo) or (p.hi is not None and max(x, y) > p.hi):
                self.err("E205", s, f"{where}: point ({fmt_default(x)}, {fmt_default(y)}) is outside "
                         f"{fmt_default(p.lo)} to {fmt_default(p.hi)}", "x and y both run from "
                         f"{fmt_default(p.lo)} to {fmt_default(p.hi)}", {"param": p.name})
                return _BAD
            if increasing and out and x <= out[-1][0]:
                self.err("E205", s, f"{where}: x values must increase from point to point",
                         "sort the points by x and give each x once", {"param": p.name})
                return _BAD
            out.append([x, y])
        if not self._count_ok(where, p, len(out), "points", span):
            return _BAD
        return out

    def _cells(self, where: str, p: ParamSig, v: Val, span: Span):
        """Grid cells: a list of (column, row) whole-number pairs, counted from 0 (IR [[c, r], ...])."""
        ex = "[(4, 9), (0, 2)]"
        if not isinstance(v, Seq):
            self.err("E204", span, f"{where} takes a list of (column, row) cells like {ex}, got {_describe(v)}",
                     None, {"param": p.name})
            return _BAD
        out = []
        for item, s in zip(v.items, v.spans or [span] * len(v.items)):
            if not (isinstance(item, Seq) and len(item.items) == 2 and all(_is_num(c) for c in item.items)):
                self.err("E204", s, f"{where}: each cell is a pair of whole numbers (column, row), got "
                         f"{_describe(item)}", f"write cells like {ex}", {"param": p.name})
                return _BAD
            c, r = (c.value for c in item.items)
            if float(c) != int(c) or float(r) != int(r):
                self.err("E206", s, f"{where}: cell ({fmt_default(c)}, {fmt_default(r)}) is not whole numbers",
                         "columns and rows are counted 0, 1, 2, ... from the top-left cell", {"param": p.name})
                return _BAD
            c, r = int(c), int(r)
            if min(c, r) < 0 or (p.hi is not None and max(c, r) > p.hi):
                self.err("E205", s, f"{where}: cell ({c}, {r}) is outside 0 to {fmt_default(p.hi)}",
                         "columns and rows are counted from 0", {"param": p.name})
                return _BAD
            out.append([c, r])
        if not self._count_ok(where, p, len(out), "cells", span):
            return _BAD
        return out

    def _grid(self, where: str, p: ParamSig, v: Val, span: Span):
        """A coarse table as text, one line per row (by_place(...)): IR = the text."""
        from patina.tex.reference.by_place import GridError, read

        ex = 'values="""\n0.2 0.5 0.9\n0.6 0.3 0.4\n"""'
        if not isinstance(v, Const) or not isinstance(v.value, str):
            self.err("E204", span, f"{where} takes text, one line per row, got {_describe(v)}", ex, {"param": p.name})
            return _BAD
        try:
            read(v.value)
        except GridError as e:
            self.err("E205", span, f"{where}, {e}", e.hint or ex, {"param": p.name, "line": e.line})
            return _BAD
        return v.value

    def _parts(self, where: str, p: ParamSig, v: Val, span: Span):
        """A layout: text with one part per line (IR: the text). The error names the line in it."""
        from patina.tex.reference.layout import EXAMPLES, LayoutError, read
        if not (isinstance(v, Const) and isinstance(v.value, str)):
            self.err("E204", span, f"{where} takes text in triple quotes, one part per line, got {_describe(v)}",
                     f"e.g. {p.name}=\"\"\"\n{EXAMPLES['box']}\n{EXAMPLES['row']}\"\"\"", {"param": p.name})
            return _BAD
        try:
            read(v.value)
        except LayoutError as e:
            shown = v.value.splitlines()[e.line - 1].strip() if v.value.splitlines() else ""
            self.err("E205", span, f"{where}, {e}" + (f" (\"{shown[:80]}\")" if shown else ""), e.hint or None,
                     {"param": p.name, "line": e.line})
            return _BAD
        return v.value

    def _stops(self, where: str, p: ParamSig, v: Val, span: Span):
        """Gradient stops: hex colours (evenly spaced) or (position, hex) pairs -> [[pos, r, g, b], ...]
        with linear RGB (the hex is sRGB, as everywhere in recipes)."""
        ex = '["#3b1d10", "#b5651d"] or [(0, "#3b1d10"), (0.7, "#b5651d")]'
        if not isinstance(v, Seq):
            self.err("E204", span, f"{where} takes a list of colours like {ex}, got {_describe(v)}",
                     None, {"param": p.name})
            return _BAD
        spans = v.spans or [span] * len(v.items)
        n = len(v.items)
        if not self._count_ok(where, p, n, "stops", span):
            return _BAD
        out, kinds = [], set()
        for i, (item, s) in enumerate(zip(v.items, spans)):
            if isinstance(item, Const) and isinstance(item.value, str):
                pos, col, kinds = (i / (n - 1) if n > 1 else 0.0), item, kinds | {"plain"}
            elif isinstance(item, Seq) and len(item.items) == 2 and _is_num(item.items[0]):
                pos, col, kinds = float(item.items[0].value), item.items[1], kinds | {"pos"}
            else:
                self.err("E204", s, f"{where}: each stop is \"#rrggbb\" or (position, \"#rrggbb\"), "
                         f"got {_describe(item)}", f"write stops like {ex}", {"param": p.name})
                return _BAD
            if not (isinstance(col, Const) and isinstance(col.value, str) and irmod.is_hex_colour(col.value)):
                shown = f"'{col.value}'" if isinstance(col, Const) and isinstance(col.value, str) else _describe(col)
                self.err("E205", s, f"{where}: {shown} is not a colour",
                         "write colours as \"#rrggbb\"", {"param": p.name})
                return _BAD
            if not 0.0 <= pos <= 1.0:
                self.err("E205", s, f"{where}: stop position {fmt_default(pos)} is outside 0 to 1", None,
                         {"param": p.name})
                return _BAD
            if out and pos < out[-1][0]:
                self.err("E205", s, f"{where}: stop positions must not go down",
                         "list the stops from position 0 to 1", {"param": p.name})
                return _BAD
            out.append([pos, *irmod.hex_to_linear(col.value)])
        if len(kinds) > 1:
            self.err("E204", span, f"{where}: give every stop a position or none of them", f"write stops like {ex}",
                     {"param": p.name})
            return _BAD
        return out

    def _number(self, where: str, p: ParamSig, v: Val, span: Span, integer: bool):
        if not _is_num(v):
            self.err("E204", span, f"{where} takes a number, got {_describe(v)}", None, {"param": p.name})
            return _BAD
        x = v.value
        lo = 0 if p.kind == "Seed" and p.lo is None else p.lo
        hi = U32_MAX if p.kind == "Seed" and p.hi is None else p.hi
        if integer and x != int(x):
            freq = p.name in ("freq", "scale", "count") or "freq" in p.name
            why = "frequencies are whole counts per tile so the pattern wraps" if freq else \
                "this parameter counts whole steps"
            self.err("W205", span, f"{where} must be a whole number, got {fmt_default(x)}: {math.floor(x + 0.5)} is used", why,
                     {"param": p.name, "value": x, "used": math.floor(x + 0.5)})
            x = math.floor(x + 0.5)
        if (lo is not None and x < lo) or (hi is not None and x > hi):
            rng = f"{fmt_default(lo)} to {fmt_default(hi)}" if lo is not None and hi is not None else \
                (f"at least {fmt_default(lo)}" if lo is not None else f"at most {fmt_default(hi)}")
            used = lo if lo is not None and x < lo else hi
            self.err("W205", span, f"{where} = {fmt_default(x)} is outside {rng}: {fmt_default(used)} is used", f"use a value from {rng}"
                     if lo is not None and hi is not None else f"use a value {rng}",
                     {"param": p.name, "value": x, "min": lo, "max": hi, "used": used, "call": where, "kind": p.kind})
            x = used
        return int(x) if integer else float(x)

    # ------------------------------------------------------------------ arithmetic

    def arith(self, op: str, operands: list[Val], span: Span, spans: list[Span]) -> Val:
        if any(isinstance(v, Poison) for v in operands):
            return POISON
        sym = {"add": "+", "sub": "-", "mul": "*", "div": "/", "neg": "-", "min": "min()", "max": "max()"}[op]
        if all(_is_num(v) for v in operands):
            xs = [v.value for v in operands]
            try:
                r = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b,
                     "div": lambda a, b: a / b, "neg": lambda a: -a, "min": min, "max": max}[op](*xs)
            except ZeroDivisionError:
                self.err("E210", span, "division by zero", "divide by a non-zero number")
                return POISON
            except OverflowError:
                r = math.inf
            if isinstance(r, int) and not isinstance(r, bool) and abs(r) > MAX_INT:
                r = float(r)  # keeps constant folding bounded
            if isinstance(r, float) and not math.isfinite(r):
                self.err("E210", span, "this expression is infinite or NaN", "keep constants finite")
                return POISON
            return Const(r, self.loc(span))
        types = []
        for v, s in zip(operands, spans):
            if _is_num(v):
                types.append("Scalar")
            elif isinstance(v, Const) and isinstance(v.value, str) and irmod.is_hex_colour(v.value):
                types.append("Color")
            elif isinstance(v, Node) and v.sig.name not in ("layer", "material"):
                types.append(v.out_types[v.default_output])
            elif isinstance(v, FIELD_VALS):
                types.append(field_type(v))
            else:
                hint = "below is the material stack; read one channel, e.g. below.height" \
                    if isinstance(v, BelowStack) else None
                if isinstance(v, HeightMode):
                    hint = (f"a height mode is not a field: it only goes in layer(..., height=...); change its "
                            f"numbers instead, e.g. {v.mode}(level=...)" if v.mode not in ("add", "subtract", "keep")
                            else "a height mode is not a field: it only goes in layer(..., height=...)"
                            + ("; for arithmetic on fields write a + b" if v.mode == "add" else ""))
                if isinstance(v, Const) and isinstance(v.value, str) and v.value.startswith("#"):
                    self.err("E205", s, f"'{v.value}' is not a colour", "write colours as \"#rrggbb\"")
                else:
                    self.err("E204", s, f"cannot use {sym} on {_describe(v)}", hint)
                return POISON
        result = _arith_type(types)
        if result is None:
            pretty = " and ".join(t if t != "Scalar" else "a number" for t in types)
            hint = "arithmetic works on Gray and Color fields and numbers" + \
                ("; turn ids into values with tile_random(x)" if "Id" in types else "")
            self.err("E204", span, f"cannot use {sym} on {pretty}", hint, {"types": types})
            return POISON
        sig = self.sig(op)
        names = ["a", "b"][: len(operands)]
        inputs = {}
        for n, v, s, t in zip(names, operands, spans, types):
            if t == "Scalar":
                inputs[n] = self.const_node("const_gray", float(v.value), v.loc)
            elif isinstance(v, Const):
                inputs[n] = self.const_node("const_color", irmod.hex_to_linear(v.value), v.loc)
            elif isinstance(v, Node):
                inputs[n] = Out(v, v.default_output)
            else:
                inputs[n] = v
        self._unavailable_use(sig, span)
        return Out(self.make_node(sig, inputs, {}, span, {"out": result}), "out")

    # ------------------------------------------------------------------ macros

    def call_macro(self, m: Macro, pos, kws, span: Span) -> Val:
        f = m.fdef
        args = f.args.posonlyargs + f.args.args + f.args.kwonlyargs
        order = [a.arg for a in args]
        signature = self._macro_sig(m)
        bound, ok = self.bind(m.name, order, pos, kws, span, signature, span)
        ndef = len(m.defaults)
        local: dict[str, Val] = {}
        for i, name in enumerate(order):
            if name in bound:
                local[name] = bound[name][0]
            elif i >= len(order) - ndef:
                local[name] = m.defaults[i - (len(order) - ndef)]
            else:
                self.err("E203", span, f"{m.name}(): missing argument '{name}'", f"signature: {signature}")
                ok = False
        if not ok:
            return POISON
        if any(fr.name == m.name for fr in self.trace):
            chain = " -> ".join([fr.name for fr in self.trace] + [m.name])
            self.err("E215", span, f"def '{m.name}' calls itself ({chain})",
                     "a def cannot call itself; write the steps out")
            return POISON
        self.n_expansions += 1
        if self.n_expansions > MAX_EXPANSIONS:
            raise TooBig("def expansions", MAX_EXPANSIONS, self.loc(span))
        self.trace.append(Frame(m.name, span if not self.trace else span))
        try:
            scope = ChainMap(local, self.globals)
            result: Val = POISON
            try:
                for s in f.body:
                    self.stmt(s, scope, top=False)
            except Stop as e:
                result = e.value
            return result
        finally:
            self.trace.pop()

    def _macro_sig(self, m: Macro) -> str:
        args = m.fdef.args.posonlyargs + m.fdef.args.args + m.fdef.args.kwonlyargs
        given = m.fdef.args.defaults + [d for d in m.fdef.args.kw_defaults if d is not None]
        nd = len(given)
        parts = []
        for i, a in enumerate(args):
            j = i - (len(args) - nd)
            parts.append(a.arg if j < 0 else f"{a.arg}={ast.unparse(given[j])}")
        return f"{m.name}({', '.join(parts)})"

    # ------------------------------------------------------------------ material constructs

    def layer_ref(self, fname: str, pos, kws, span: Span, fspan: Span) -> Val:
        bound, ok = self.bind(fname, ["name"], pos, kws, span, f'{fname}("layer name")', fspan)
        if not ok:
            return POISON
        if "name" not in bound:
            self.err("E203", fspan, f"{fname}() needs a layer name", f'write {fname}("paint")')
            return POISON
        v, s = bound["name"]
        if not (isinstance(v, Const) and isinstance(v.value, str)):
            if not isinstance(v, Poison):
                self.err("E204", s, f"{fname}() takes a layer name in quotes, got {_describe(v)}",
                         f'write {fname}("paint")')
            return POISON
        ref = LayerRef("mask" if fname == "mask_of" else "alpha", v.value, self.loc(span))
        self.layer_refs.append(ref)
        return ref

    def height_mode(self, mode: str, pos, kws, span: Span) -> Val:
        params_sig = HEIGHT_MODES[mode]
        bound, ok = self.bind(mode, [p.name for p in params_sig], pos, kws, span, self._mode_sig(mode), span)
        params: dict[str, Any] = {"mode": mode}
        maps = {}
        for p in params_sig:
            if p.name in bound and p.name in FIELD_HEIGHT and isinstance(bound[p.name][0], (Node, *FIELD_VALS)):
                f = self.to_field(bound[p.name][0], "Gray", f"{mode}(): {p.name}", bound[p.name][1])
                if f is POISON:
                    ok = False
                maps[FIELD_HEIGHT[p.name]] = f
                params[p.name] = 0.0 if p.name == "level" else 1.0
            elif p.name in bound:
                r = self.coerce_param(mode, p, *bound[p.name])
                if r is _BAD:
                    ok = False
                if p.name not in OPTIONAL_HEIGHT or r != 0:     # off stays out of the IR (existing IR is unchanged)
                    params[p.name] = r
            elif p.name not in OPTIONAL_HEIGHT:
                params[p.name] = default_json(p)
        if "covers" in bound and params.get("covers", 0) == 0 and ok:
            params["covers"] = 1e-6                                 # written out, 0 means that it hides nothing; left out, that level alone decides
        if params.get("covers") and "ragged" not in bound:
            params["ragged"] = RAGGED_WITH_COVERS
        return HeightMode(mode, params, self.loc(span), maps) if ok else POISON

    def layer_call(self, c: ast.Call, scope, receiver, span: Span, sig: Sig) -> Val:
        fspan = self.span(c.func)
        shift = 1 if receiver else 0
        # the 4th positional argument is the height mode and needs the height context
        pos = [(self.eval(a, scope, height_ctx=i + shift == 3), self.span(a)) for i, a in enumerate(c.args)]
        kws = [(k.arg, self.eval(k.value, scope, height_ctx=k.arg == "height"), self.span(k.value), self.kw_span(k))
               for k in c.keywords]
        if receiver:
            pos.insert(0, receiver)
        order = ["name", "surface", "mask", "height", "opacity", "blend_albedo", "small"]
        signature = 'layer(name, surface, mask=1, height=keep(), opacity=1, blend_albedo="normal", small=False)'
        bound, ok = self.bind("layer", order, pos, kws, span, signature, fspan)
        self._unavailable_use(sig, fspan)
        name = None
        if "name" not in bound:
            self.err("E203", fspan, "layer(): missing the layer name", f"signature: {signature}")
            ok = False
        else:
            v, s = bound["name"]
            if isinstance(v, Const) and isinstance(v.value, str):
                name = v.value
                bad = sorted({c for c in name if c in ".:"})
                if not name.strip():
                    self.err("E204", s, "layer(): the name is empty",
                             'give every layer a name of its own, like layer("paint", paint, ...)')
                    ok = False
                elif bad:
                    # output names are layer:<name>.<part>; "." and ":" would make them ambiguous
                    self.err("E204", s, f"layer(): the name \"{name}\" contains "
                                        + " and ".join(f'"{c}"' for c in bad),
                             "layer names are used in output names like layer:rust.mask; use letters, "
                             "digits, _ or -", {"name": name})
                    ok = False
            elif not isinstance(v, Poison):
                self.err("E204", s, f"layer(): the name must be a string in quotes, got {_describe(v)}",
                         'write layer("paint", paint, ...)')
                ok = False
            else:
                ok = False
        inputs = {}
        if "surface" not in bound:
            self.err("E203", fspan, "layer(): missing the surface", f"signature: {signature}")
            ok = False
        else:
            v = self.to_field(bound["surface"][0], "Surface", "layer(): surface", bound["surface"][1])
            if v is POISON:
                ok = False
            else:
                inputs["surface"] = v
        if "mask" in bound:
            v = self.to_field(bound["mask"][0], "Gray", "layer(): mask", bound["mask"][1], is_mask=True)
            if v is POISON:
                ok = False
            else:
                inputs["mask"] = v
        height = {"mode": "keep"}
        if "height" in bound:
            v, s = bound["height"]
            if isinstance(v, HeightMode):
                height = v.params
                inputs.update(v.maps)
            elif not isinstance(v, Poison):
                self.err("E204", s, f"layer(): height takes a height mode, got {_describe(v)}",
                         "use add(thickness=...), subtract(depth=...), height_max(...), height_min(...), "
                         "height_blend(...), replace(...) or keep()")
                ok = False
            else:
                ok = False
        elif "surface" in inputs and "height" in (getattr(getattr(inputs["surface"], "node", inputs["surface"]),
                                                          "inputs", None) or {}):
            self.err("W236", fspan, f"layer \"{name}\": its surface has a height, but the layer names no height mode, "
                                    f"so that height is not used: the layer only paints colour",
                     "material that lies on the surface (mortar, mud, snow, moss, thick paint): "
                     "height=height_max(level=0, follow=0.03, fillet=0.05) lets the higher of the two show; a thin even "
                     "coat: height=add(thickness=0.05); a stain: height=keep(), or leave the height out of the surface",
                     {"layer": name})
        params: dict[str, Any] = {"name": name, "height": height}
        p_op = sig.param("opacity")
        if "opacity" in bound:
            r = self.coerce_param("layer", p_op, *bound["opacity"])
            if r is _BAD:
                ok = False
            params["opacity"] = r
        else:
            params["opacity"] = default_json(p_op)
        if "blend_albedo" in bound:
            r = self.coerce_param("layer", sig.param("blend_albedo"), *bound["blend_albedo"])
            if r is _BAD:
                ok = False
            elif r != "normal":     # the default stays out of the IR (existing IR is unchanged)
                params["blend_albedo"] = r
        if "small" in bound:
            r = self.coerce_param("layer", sig.param("small"), *bound["small"])
            if r is _BAD:
                ok = False
            elif r is True:         # the default (False) stays out of the IR
                params["small"] = True
        if not ok:
            return POISON
        n = self.make_node(sig, inputs, params, span, extra={"name": name})
        n.deps = n.deps | {LAYER}
        return n

    # ------------------------------------------------------------------ scan(...)

    SCAN_ATTRS = ("relief", "tile", "depth")

    def scan_call(self, pos, kws, span: Span, fspan: Span, sig: Sig) -> Val:
        """scan(name, repeat=None, tile=None, rotate=0, offset=(0, 0), unit="cm", normal_y="gl"):
        one ``scan`` source record (the evaluator uploads its channels, patina.tex.scan) and a
        surface over them. The set is resolved now, so a wrong name is a check error."""
        from patina.tex import scan as scanmod

        order = ["name", "repeat", "tile", "rotate", "offset", "unit", "normal_y"]
        bound, ok = self.bind("scan", order, pos, kws, span, sig.signature(), fspan)
        self._unavailable_use(sig, fspan)
        if hasattr(self, "mesh_names"):
            self.err("E303", fspan, "scan() is not available in an asset's material (a scan tiles a square, "
                                    "not a UV atlas)",
                     'put the scan in a tiling recipe and project it: triplanar("tiles/brick.pat", '
                     "prop.position, prop.normal_ws, scale=2)", {"node": "scan"})
            return POISON
        ps = {p.name: p for p in sig.params}
        name = None
        if "name" not in bound:
            self.err("E203", fspan, "scan(): missing the set name", f"signature: {sig.signature()}")
            ok = False
        else:
            v, s = bound["name"]
            if isinstance(v, Const) and isinstance(v.value, str):
                name = v.value
            elif not isinstance(v, Poison):
                self.err("E204", s, f"scan(): name takes a set name in quotes, got {_describe(v)}",
                         'write scan("Brick_Modern_vhjmeaf")')
                ok = False
            else:
                ok = False
        repeat = None
        if "repeat" in bound and not (isinstance(bound["repeat"][0], Const) and bound["repeat"][0].value is None):
            v, s = bound["repeat"]
            p = ps["repeat"]
            if _is_num(v):
                r = self._number("scan(): repeat", p, v, s, integer=True)
                repeat = _BAD if r is _BAD else [r, r]
            else:
                repeat = self.coerce_param("scan", p, v, s)
            if repeat is _BAD:
                ok = False
        tile = None
        if "tile" in bound and not (isinstance(bound["tile"][0], Const) and bound["tile"][0].value is None):
            tile = self.coerce_param("scan", ps["tile"], *bound["tile"])
            if tile is _BAD:
                ok = False
            if repeat is not None:
                self.err("E213", bound["tile"][1], "scan(): give repeat or tile, not both",
                         "repeat counts copies across the tile; tile gives its width in metres")
                ok = False
        rotate = 0
        if "rotate" in bound:
            v, s = bound["rotate"]
            if _is_num(v) and float(v.value) in (0.0, 90.0, 180.0, 270.0):
                rotate = int(v.value)
            elif not isinstance(v, Poison):
                self.err("E205", s, f"scan(): rotate takes 0, 90, 180 or 270 (degrees, clockwise), got "
                                    f"{fmt_default(v.value) if isinstance(v, Const) else _describe(v)}",
                         "a scan tiles only when turned by quarter turns", {"param": "rotate"})
                ok = False
            else:
                ok = False
        offset = [0.0, 0.0]
        if "offset" in bound:
            offset = self.coerce_param("scan", ps["offset"], *bound["offset"])
            if offset is _BAD:
                ok = False
        unit = "cm"
        if "unit" in bound:
            unit = self.coerce_param("scan", ps["unit"], *bound["unit"])
            if unit is _BAD:
                ok = False
        normal_y = "gl"
        if "normal_y" in bound:
            normal_y = self.coerce_param("scan", ps["normal_y"], *bound["normal_y"])
            if normal_y is _BAD:
                ok = False
        if not ok or name is None:
            return POISON
        nspan = bound["name"][1]
        try:
            info = scanmod.resolve(name)
            lay = scanmod.layout(info.size_m, info.height_m, repeat=repeat, tile=tile, rotate=rotate, unit=unit)
        except scanmod.ScanError as e:
            where = bound["tile"][1] if e.code == "E205" and "tile" in bound else nspan
            self.err(e.code, where, e.message, e.hint, e.data)
            return POISON
        if lay.stretched:
            self.err("W291", span, f"scan(): repeat {tuple(lay.repeat)} stretches the {info.size_m[0]:g} x "
                                   f"{info.size_m[1]:g} m scan (the tile is {lay.tile_m[0]:g} x {lay.tile_m[1]:g} m)",
                     "leave repeat out for the scan's own aspect, or give tile= in metres",
                     {"repeat": list(lay.repeat), "tile_m": list(lay.tile_m)})
        src_sig = self._scan_source_sig(sig)
        params = {"set": name, "repeat": [int(lay.repeat[0]), int(lay.repeat[1])], "rotate": rotate,
                  "offset": [float(offset[0]), float(offset[1])], "unit": unit, "normal_y": normal_y,
                  "size_m": [float(info.size_m[0]), float(info.size_m[1])], "height_m": float(info.height_m)}
        src = self.make_node(src_sig, {}, params, span)
        metal = self.const_node("const_gray", 0.0, self.loc(span))
        surf_sig = self.sig("surface")
        self._unavailable_use(surf_sig, fspan)
        inputs = {"albedo": Out(src, "albedo"), "roughness": Out(src, "roughness"), "metallic": metal,
                  "height": Out(src, "height"), "detail": Out(src, "detail")}
        return self.make_node(surf_sig, inputs, {}, span, out_types={"out": "Surface"},
                              extra={"scan": src, "layout": lay, "info": info})

    def _scan_source_sig(self, sig: Sig) -> Sig:
        from patina.tex.scan import OUTPUTS

        if "__scan_source" not in self._sig_cache:
            self._sig_cache["__scan_source"] = Sig("scan", "scan", version=sig.version, outputs=dict(OUTPUTS),
                                                   default_output="albedo", available=sig.available)
        return self._sig_cache["__scan_source"]

    def scan_attribute(self, base: Node, attr: str, span: Span) -> Val:
        from patina.tex.scan import OUTPUTS

        src, lay = base.extra["scan"], base.extra["layout"]
        if attr in OUTPUTS:
            return Out(src, attr)
        loc = self.loc(span)
        if attr == "relief":
            return Const(float(lay.relief), loc)
        if attr == "tile":
            return Const(float(lay.tile_m[0]), loc)
        if attr == "depth":
            return Const(float(lay.depth), loc)
        names = list(SURFACE_CHANNELS) + [o for o in OUTPUTS if o not in SURFACE_CHANNELS] + list(self.SCAN_ATTRS)
        sug = suggest(attr, names)
        self.err("E211", span, f"scan() has no field or number '{attr}'",
                 (f"did you mean '{sug[0]}'? " if sug else "") + "fields: " + ", ".join(
                     n for n in names if n not in self.SCAN_ATTRS) + "; numbers: " + ", ".join(self.SCAN_ATTRS),
                 {"output": attr, "suggestions": sug})
        return POISON

    def material_call(self, pos, kws, span: Span, fspan: Span, sig: Sig, allowed: bool) -> Val:
        signature = ("material(base, layers=[], relief=0.01, wrap=True, ao_radius=0.05, height_range=None, "
                     "tile_size=None, tile=\"xy\")")
        if not allowed or self.trace:
            self.err("E214", fspan, "material(...) must be a statement of its own at the top level",
                     "write material(...) on its own line, outside any def or expression")
            return POISON
        if self.material is not None:
            self.err("E214", fspan, "the recipe has more than one material(...)",
                     "a recipe makes one material; merge the layers into one material(...) call")
            return POISON
        own = [k for k in kws if k[0] in SURFACE_CHANNELS]
        if own and not pos and not any(k[0] == "base" for k in kws):        # material(albedo=.., height=..): the maps of the base, without surface(..)
            pos, kws = [(self.node_call(self.sig("surface"), [], own, span, fspan), fspan)], [k for k in kws if k[0] not in SURFACE_CHANNELS]
        bound, ok = self.bind("material", ["base", "layers", "relief", "wrap", "ao_radius", "height_range",
                                           "tile_size", "tile"], pos, kws,
                              span, signature, fspan)
        self._unavailable_use(sig, fspan)
        inputs = {}
        if "base" not in bound:
            self.err("E203", fspan, "material(): missing the base surface", f"signature: {signature}")
            ok = False
        else:
            v = self.to_field(bound["base"][0], "Surface", "material(): base", bound["base"][1])
            if v is POISON:
                ok = False
            else:
                inputs["base"] = v
        layers: list[Node] = []
        if "layers" in bound:
            v, s = bound["layers"]
            if isinstance(v, Seq):
                seen: dict[str, Node] = {}
                for item, item_span in zip(v.items, v.spans or [s] * len(v.items)):
                    if isinstance(item, Node) and item.sig.name == "layer":
                        nm = item.extra["name"]
                        if nm in seen:
                            self.err("E208", item_span, f"two layers are named '{nm}'",
                                     "give every layer its own name")
                            ok = False
                        seen[nm] = item
                        layers.append(item)
                    elif not isinstance(item, Poison):
                        self.err("E204", item_span,
                                 f"material(): layers takes layer(...) entries, got {_describe(item)}",
                                 'write layer("name", surface, mask=...)')
                        ok = False
                    else:
                        ok = False
            elif not isinstance(v, Poison):
                self.err("E204", s, f"material(): layers takes a list, got {_describe(v)}",
                         'write layers=[layer("paint", paint, mask=...), ...]')
                ok = False
            else:
                ok = False
        params = {}
        for p in sig.params:
            if p.name in bound:
                r = self.coerce_param("material", p, *bound[p.name])
                if r is _BAD:
                    ok = False
                params[p.name] = r
            else:
                params[p.name] = default_json(p)
        if "height_range" in bound:
            # written to the IR only when given, so existing IR (and its hash) is unchanged
            v, vspan = bound["height_range"]
            hp = ParamSig("height_range", "Vec2Param", None, -HEIGHT_RANGE_MAX, HEIGHT_RANGE_MAX)
            r = self.coerce_param("material", hp, v, vspan)
            if r is _BAD:
                ok = False
            elif not r[0] < r[1]:
                self.err("E205", vspan, f"material(): height_range ({fmt_default(r[0])}, {fmt_default(r[1])}) "
                                        "needs lo < hi",
                         "height_range=(lo, hi) in raw height units, the lowest height first",
                         {"param": "height_range", "value": r})
                ok = False
            else:
                params["height_range"] = [float(r[0]), float(r[1])]
        if "tile_size" in bound:
            # metres across one tile (or (across, down) for a texture mapped to a non-square area), for
            # readouts in millimetres; only in the IR when given
            v, vspan = bound["tile_size"]
            two = isinstance(v, Seq)
            tp = ParamSig("tile_size", "Vec2Param" if two else "Float", None, TILE_SIZE_RANGE[0], TILE_SIZE_RANGE[1])
            r = self.coerce_param("material", tp, v, vspan)
            if r is _BAD:
                ok = False
            elif two and not 0.01 <= float(r[1]) / float(r[0]) <= 100:
                self.err("E205", vspan, f"material(): tile_size=({float(r[0]):g}, {float(r[1]):g}) is more than 100 times as long one "
                         "way as the other", "make a shorter piece and repeat it")
                r, ok = _BAD, False
            elif two and abs(float(r[0]) - float(r[1])) > 1e-12:
                params["tile_size"] = [float(r[0]), float(r[1])]
            else:
                params["tile_size"] = float(r[0] if two else r)
            if r is not _BAD:
                self.tile_size = params["tile_size"]   # for real sizes in E205 (real_size_notes)
        if "tile" in bound:
            # "x": a strip that repeats across only (wall strips, trims); "none": an atlas, no border meets another; in the IR only when given
            v, vspan = bound["tile"]
            if isinstance(v, Const) and v.value in ("xy", "x", "none"):
                if v.value != "xy":
                    params["tile"] = self.tile = v.value
            elif not isinstance(v, Poison):
                self.err("E205", vspan, f"material(): tile={_describe(v)} is not \"xy\", \"x\" or \"none\"",
                         'tile="x" makes a strip that repeats across but not down (a wall from floor to '
                         'ceiling, a trim), tile="none" an atlas on an existing mesh (no border meets another); leave it out to tile both ways',
                         {"param": "tile", "value": getattr(v, "value", None), "choices": ["xy", "x", "none"]})
                ok = False
            else:
                ok = False
        if not ok:
            return POISON
        if params.get("wrap") is False:
            self.wrap = False
        n = self.make_node(sig, inputs, params, span, extra={"layers": layers})
        self.material = n
        self.events.append(Event("material", None, n))
        return n


def _arith_type(types: list[str]) -> str | None:
    fields = [t for t in types if t != "Scalar"]
    if any(t in ("Id", "Surface", "Stack") for t in fields):
        return None
    if any(t == "Any" for t in fields):
        rest = [t for t in fields if t != "Any"]
        return rest[0] if rest else "Any"
    kinds = set(fields)
    if kinds <= {"Gray"}:
        return "Gray"
    if kinds <= {"Gray", "Color"}:
        return "Color"
    if len(kinds) == 1:  # Vec2 with Vec2 (and numbers), Vec3 with Vec3
        return fields[0]
    return None


def default_json(p: ParamSig):
    d = p.default
    if p.kind in ("Float", "Length") and isinstance(d, (int, float)) and not isinstance(d, bool):
        return float(d)
    if p.kind in ("Int", "Seed") and isinstance(d, (int, float)) and not isinstance(d, bool):
        return int(d)
    if isinstance(d, str) and p.kind == "ColorParam" and irmod.is_hex_colour(d):
        return irmod.hex_to_linear(d)
    return _jsonify(d)


def _jsonify(d):
    if isinstance(d, tuple):
        return [_jsonify(x) for x in d]
    if isinstance(d, list):
        return [_jsonify(x) for x in d]
    return d


def to_json_const(v: Val):
    if isinstance(v, Const):
        return v.value
    if isinstance(v, Seq):
        out = []
        for item in v.items:
            r = to_json_const(item)
            if r is _BAD:
                return _BAD
            out.append(r)
        return out
    return _BAD


# --------------------------------------------------------------------------- lowering


@dataclass
class LayerCtx:
    index: int
    name: str
    below_ref: str
    earlier: dict  # layer name -> layer node id
    later: list


class Lowerer:
    def __init__(self, interp: Interp):
        self.it = interp
        self.nodes: list[dict] = []
        self.memo: dict = {}
        self.consumed: set[int] = set()
        self.names: dict[str, str] = {}
        self.outputs: dict[str, str] = {}

    def emit(self, sig: Sig, params: dict, inputs: dict, loc: Loc) -> str:
        if len(self.nodes) >= MAX_NODES:
            raise TooBig("IR nodes", MAX_NODES, loc)
        nid = f"n{len(self.nodes)}"
        rec = {"id": nid, "type": sig.name, "version": sig.version if sig.available else 0,
               "params": params, "inputs": inputs, "src": list(loc.src)}
        if loc.via is not None:
            rec["via"] = list(loc.via)
        self.nodes.append(rec)
        return nid

    def run(self) -> None:
        for ev in self.it.events:
            v = ev.value
            if ev.kind == "material":
                self.lower_material(v)
                continue
            if isinstance(v, Node) and v.sig.name == "material":
                mid = self.memo.get(("material", id(v)))
                if ev.name and mid:
                    self.names[ev.name] = mid
                continue
            if isinstance(v, (Node, Out)) and not v.deps:
                if isinstance(v, Node):
                    nid = self.lower_node(v, None)
                    if nid is not None and ev.name:
                        self.names[ev.name] = f"{nid}.{v.default_output}" if len(v.out_types) == 1 else nid
                else:
                    ref = self.lower_field(v, None)
                    if ref is not None and ev.name:
                        self.names[ev.name] = ref
        self._context_names()
        # stack reads that never reached a layer
        if self.it.material is not None or not self.it.material_attempted:
            for r in self.it.below_refs:
                if id(r) not in self.consumed:
                    self.it.err("E207", r.loc, "below is read outside a layer",
                                "use it in a value that goes into layer(..., mask=...) of material(...)")
            for r in self.it.layer_refs:
                if id(r) not in self.consumed:
                    fn = "mask_of" if r.kind == "mask" else "alpha_of"
                    self.it.err("E208", r.loc, f"{fn}(\"{r.name}\") is used outside a layer",
                                f"{fn}() reads an earlier layer, so it only works inside a later layer's mask")

    def _context_names(self) -> None:
        """Names whose value reads ``below`` (or an earlier layer) exist once per layer that uses them:
        ``names["low@verdigris"]`` is ``low`` as computed inside layer ``verdigris``. Only nodes the
        material already lowered are named (no node is added), so the IR and its hash do not change
        (``names`` is not part of the hash). ``stats``/``inspect`` resolve ``low`` to these."""
        layer_names = getattr(self, "ctx_names", {})
        for ev in self.it.events:
            v = ev.value
            if ev.kind != "bind" or not ev.name or ev.name in self.names:
                continue
            for idx, lname in layer_names.items():
                ref = None
                if isinstance(v, Out) and v.deps:
                    nid = self.memo.get((id(v.node), idx))
                    ref = f"{nid}.{v.output}" if nid is not None else None
                elif isinstance(v, Node) and v.deps and v.sig.name not in ("layer", "material"):
                    nid = self.memo.get((id(v), idx))
                    if nid is not None:
                        ref = f"{nid}.{v.default_output}" if len(v.out_types) == 1 else nid
                elif isinstance(v, BelowRef):
                    nid = self.memo.get(("below", idx, v.channel))
                    ref = f"{nid}.out" if nid is not None else None
                if ref is not None:
                    self.names[f"{ev.name}@{lname}"] = ref

    def lower_node(self, n: Node, ctx: LayerCtx | None) -> str | None:
        key = (id(n), ctx.index if (ctx is not None and n.deps) else None)
        if key in self.memo:
            return self.memo[key]
        if n.sig.name == "layer":
            return None  # only lowered through material()
        if n.sig.name == "material":
            return self.memo.get(("material", id(n)))  # lowered once, at its statement
        self._lower_inputs_first(n, ctx)
        inputs = {}
        ok = True
        for name, v in n.inputs.items():
            r = self.lower_field(v, ctx)
            if r is None:
                ok = False
            else:
                inputs[name] = r
        nid = self.emit(n.sig, n.params, inputs, n.loc) if ok else None
        self.memo[key] = nid
        return nid

    def _lower_inputs_first(self, n: Node, ctx: LayerCtx | None) -> None:
        """Lower the node's upstream nodes deepest first with an explicit stack, so the recursive
        lower_node/lower_field calls below find them in the memo: a long chain of nodes cannot hit
        Python's recursion limit."""
        def key(m):
            return (id(m), ctx.index if (ctx is not None and m.deps) else None)

        # children pushed in reverse: the first input is lowered first, as the recursive walk did
        stack = [(v.node, False) for v in reversed(list(n.inputs.values())) if isinstance(v, Out)]
        while stack:
            m, expanded = stack.pop()
            if key(m) in self.memo or m.sig.name in ("layer", "material"):
                continue
            if expanded:
                self.lower_node(m, ctx)
                continue
            stack.append((m, True))
            stack.extend((v.node, False) for v in reversed(list(m.inputs.values())) if isinstance(v, Out))

    def lower_field(self, v: Val, ctx: LayerCtx | None) -> str | None:
        if isinstance(v, Out):
            nid = self.lower_node(v.node, ctx)
            return f"{nid}.{v.output}" if nid is not None else None
        if isinstance(v, BelowRef):
            if ctx is None:
                self.consumed.add(id(v))
                self.it.err("E207", v.loc, "below is read outside a layer",
                            "below is the stack under the current layer; use it only in a layer's mask or surface")
                return None
            self.consumed.add(id(v))
            key = ("below", ctx.index, v.channel)
            if key not in self.memo:
                sig = self.it.sig("below")
                self.memo[key] = self.emit(sig, {"channel": v.channel}, {"stack": ctx.below_ref}, v.loc)
            return f"{self.memo[key]}.out"
        if isinstance(v, LayerRef):
            fn = "mask_of" if v.kind == "mask" else "alpha_of"
            self.consumed.add(id(v))
            if ctx is None:
                self.it.err("E208", v.loc, f"{fn}(\"{v.name}\") is used outside a layer",
                            f"{fn}() reads an earlier layer, so it only works inside a later layer's mask")
                return None
            if v.name in ctx.earlier:
                return f"{ctx.earlier[v.name]}.{v.kind}"
            if v.name == ctx.name:
                self.it.err("E208", v.loc, f"layer '{ctx.name}' reads its own {v.kind} with {fn}()",
                            "a layer can only read layers below it", {"layer": v.name})
            elif v.name in ctx.later:
                self.it.err("E208", v.loc, f"{fn}(\"{v.name}\") names a later layer",
                            f"layer '{v.name}' comes after '{ctx.name}'; move it below '{ctx.name}' in the layers list",
                            {"layer": v.name})
            else:
                earlier = list(ctx.earlier)
                sug = suggest(v.name, earlier + ctx.later)
                hint = (f"did you mean '{sug[0]}'? " if sug else "") + \
                    ("earlier layers: " + ", ".join(earlier) if earlier else "there is no earlier layer")
                self.it.err("E208", v.loc, f"{fn}(\"{v.name}\") names no layer", hint,
                            {"layer": v.name, "suggestions": sug})
            return None
        return None

    def lower_material(self, m: Node) -> None:
        base = self.lower_field(m.inputs["base"], None)
        stack = base
        earlier: dict[str, str] = {}
        layers: list[Node] = m.extra["layers"]
        names = [l.extra["name"] for l in layers]
        self.ctx_names = {i: n for i, n in enumerate(names)}
        for i, layer in enumerate(layers):
            ctx = LayerCtx(i, layer.extra["name"], stack or "n0.out", dict(earlier), names[i + 1:])
            inputs = {}
            ok = stack is not None
            for nm in ("surface", "mask", "height_level", "height_scale"):
                if nm in layer.inputs:
                    r = self.lower_field(layer.inputs[nm], ctx)
                    if r is None:
                        ok = False
                    inputs[nm] = r
            if ok:
                lid = self.emit(layer.sig, layer.params, {"below": stack, **inputs}, layer.loc)
                earlier[layer.extra["name"]] = lid
                stack = f"{lid}.stack"
            else:
                stack = None
        if stack is None:
            return
        mid = self.emit(m.sig, m.params, {"stack": stack}, m.loc)
        self.memo[("material", id(m))] = mid
        self.outputs = {ch: f"{mid}.{ch}" for ch in m.out_types}


# --------------------------------------------------------------------------- entry points


def _same_noise_warnings(it: Interp, nodes: list[dict], file: str) -> list[Diagnostic]:
    """W270: two seeded generators with the same type and parameters give the same field."""
    first: dict[str, dict] = {}
    out = []
    for rec in nodes:
        if rec["inputs"]:
            continue
        sig = it.sig(rec["type"])
        if sig is None or rec["type"] == "by_place" or rec["type"].startswith("own_") or not any(p.kind == "Seed" for p in sig.params):      # two equal tables are no pattern
            continue
        key = irmod.canonical({"type": rec["type"], "params": rec["params"]}).decode("utf-8")
        if key not in first:
            first[key] = rec
            continue
        f = first[key]
        call = f"{rec['type']}(" + ", ".join(f"{k}={fmt_default(v)}" for k, v in sorted(rec["params"].items())) + ")"
        out.append(Diagnostic(
            "W270", f"{call} appears again with the same seed, so both make the same pattern",
            "pass seed=N to one of them for a different pattern, or name the first one and reuse the name",
            file, tuple(rec["src"]), related=[Related("the first one", file, tuple(f["src"]))]))
    return out


@dataclass
class CompileResult:
    ir: dict | None
    diagnostics: list[Diagnostic]
    ir_hash: str | None = None
    file: str = "<recipe>"

    @property
    def ok(self) -> bool:
        return not has_errors(self.diagnostics)


def compile_recipe(text: str, file: str = "<recipe>", *, registry: Any = None, require_material: bool = False,
                   kind: str | None = None, base: str | Path | None = None) -> CompileResult:
    """Compile recipe text to IR. Never raises for recipe errors; they come back as diagnostics. ``base``: the recipe's folder (use("file.pat"))."""
    if registry is None:
        from patina.core.registry import get_registry
        registry = get_registry()
    nbytes = len(text.encode("utf-8", "surrogatepass"))
    if nbytes > MAX_SOURCE_BYTES:
        return CompileResult(None, [Diagnostic(
            "E217", f"the recipe is {nbytes} bytes; the limit is {MAX_SOURCE_BYTES} bytes",
            "split it into smaller recipes", file, data={"limit": "source bytes", "max": MAX_SOURCE_BYTES})],
            None, file)
    try:
        parsed = parse(text, file, base, plain=True)
    except (RecursionError, MemoryError):
        return CompileResult(None, [Diagnostic("E217", "the recipe is nested too deeply to parse",
                                               "split long expressions into several lines", file,
                                               data={"limit": "nesting"})], None, file)
    if parsed.tree is None or has_errors(parsed.diagnostics):
        return CompileResult(None, parsed.diagnostics, None, file)
    it = Interp(parsed, registry)
    low = Lowerer(it)
    try:
        it.run()
        low.run()
    except TooBig as e:
        it.trace.clear()
        what = {"nodes": "nodes", "IR nodes": "nodes", "def expansions": "def calls", "steps": "loop rounds and lines"}[e.what]
        hint = "a def that calls another def twice doubles at each level; call it fewer times or " \
            "save shared results in a name" if e.what == "def expansions" else \
            "the recipe builds too many nodes; simplify it or reuse values by name"
        it.err("E217", e.loc, f"the recipe expands to more than {e.limit} {what}", hint,
               {"limit": e.what, "max": e.limit})
    except (RecursionError, MemoryError) as e:
        it.diags.append(Diagnostic("E217", f"the recipe is too large to compile ({type(e).__name__})",
                                   "simplify the recipe", file, data={"limit": "nesting"}))
    except Stop as e:
        it.diags.append(Diagnostic("E101", f"'{e.kind}' stands where it has no meaning", None, file))
    except OverflowError:
        it.diags.append(Diagnostic("E205", "a number in the recipe is too large", "use smaller numbers", file))
    diags = list(parsed.diagnostics) + it.diags
    from patina.lang.checks import real_size_notes

    real_size_notes(diags, getattr(it, "tile_size", None))
    if require_material and it.material is None and not it.material_attempted:
        diags.append(Diagnostic("E209", "the recipe has no material(...)",
                                "add material(base=..., layers=[...]) at the end, or render one value with --output NAME",
                                file))
    if has_errors(diags):
        return CompileResult(None, diags, None, file)
    diags += _same_noise_warnings(it, low.nodes, file)
    from patina.lang.checks import (mask_range_warnings, parity_warnings, retired_warnings, unused_name_warnings,
                                     worley_stretch_warnings)

    diags += unused_name_warnings(parsed.tree, it.src, file, it.material is not None)
    if kind is None:
        kind = "asset" if file.endswith(".asset") else "material"
    doc = {
        "patina_ir": irmod.IR_VERSION,
        "kind": kind,
        "seed": it.seed,
        "wrap": it.wrap,
        **({"tile": it.tile} if getattr(it, "tile", "xy") != "xy" else {}),
        "nodes": low.nodes,
        "outputs": low.outputs,
        "names": low.names,
        **({"own": {n["type"]: it.own[n["type"]] for n in low.nodes if n["type"] in it.own}} if it.own else {}),
        "source": {"path": file, "sha256": irmod.sha256_hex(text.encode("utf-8"))},
    }
    try:
        h = irmod.ir_hash(doc)
    except ValueError as e:
        diags.append(Diagnostic("E210", f"the compiled recipe holds a NaN or infinite value: {e}", None, file))
        return CompileResult(None, diags, None, file)
    diags += mask_range_warnings(doc, registry, file, text=text)
    diags += worley_stretch_warnings(doc, file, text)
    diags += parity_warnings(doc, file, text)
    diags += retired_warnings(doc, registry, file)
    return CompileResult(doc, diags, h, file)


def compile_file(path: str | Path, *, registry: Any = None, require_material: bool = False,
                 display_name: str | None = None) -> CompileResult:
    p = Path(path)
    name = display_name if display_name is not None else str(path)
    try:
        text = p.read_bytes().decode("utf-8")
    except UnicodeDecodeError as e:
        return CompileResult(None, [Diagnostic("E100", f"the recipe is not UTF-8 text ({e.reason})", None, name)],
                             None, name)
    return compile_recipe(text, name, registry=registry, require_material=require_material, base=p.parent)
