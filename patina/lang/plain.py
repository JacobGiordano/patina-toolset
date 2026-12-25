"""Plain Python in recipes: loops, ``if``, comparisons, lists, f-strings, ``math`` and ``random``.

A recipe is still never run by Python. ``Loose`` lets these constructs through the whitelist and ``PlainPython`` (mixed into ``interp.Interp``)
carries them out itself on the values of the compiler: numbers, strings and lists are worked out while compiling, fields become nodes. So
``x if mask else y``, ``a > b`` and ``a and b`` also work per pixel. What a loop does is unrolled; ``MAX_STEPS`` bounds all of it.

The rule for everything here: what a person or a model would write in a script should simply work. A refusal is for what cannot have a meaning.
"""

from __future__ import annotations

import ast
import math
import re

from patina.lang.parser import _EXPR_HINTS, _STMT_HINTS, _Whitelist, is_reserved
from patina.lang.pixel import kind_of

MAX_STEPS = 400_000                 # statements and loop rounds carried out while compiling
MAX_TEXT = 8 * 1024 * 1024          # characters in one string, items in one list

BINOPS = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.Pow: "pow", ast.Mod: "mod", ast.FloorDiv: "floordiv"}
MODULES = ("math", "random")
TEXT_METHODS = ("join", "strip", "split", "splitlines", "replace", "lower", "upper", "startswith", "endswith")
LIST_METHODS = ("append", "extend")
_LOOSE_EXPR = (ast.IfExp, ast.ListComp, ast.GeneratorExp, ast.Subscript, ast.Compare, ast.BoolOp, ast.JoinedStr, ast.Starred)


class Stop(Exception):
    """break, continue or return inside a loop or an if."""

    def __init__(self, kind: str, value=None):
        self.kind, self.value = kind, value


class Loose(_Whitelist):
    """The whitelist of a recipe (.pat)."""

    in_loop = 0

    def stmt(self, s: ast.stmt, in_def: bool) -> None:
        if isinstance(s, ast.For):
            self.target(s.target)
            self.expr(s.iter)
            self.in_loop += 1
            self.block(s.body, in_def)
            self.in_loop -= 1
            self.block(s.orelse, in_def)
        elif isinstance(s, ast.While):
            self.expr(s.test)
            self.in_loop += 1
            self.block(s.body, in_def)
            self.in_loop -= 1
            self.block(s.orelse, in_def)
        elif isinstance(s, ast.If):
            self.expr(s.test)
            self.block(s.body, in_def)
            self.block(s.orelse, in_def)
        elif isinstance(s, (ast.Break, ast.Continue)) and self.in_loop or isinstance(s, ast.Pass):
            pass
        elif isinstance(s, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in s.names] if isinstance(s, ast.Import) else [s.module]
            if any(n not in MODULES for n in names) or any(a.asname for a in s.names) and isinstance(s, ast.ImportFrom):
                self.err("E101", self.src.span(s), "only math and random can be imported", "every node is there already (patina nodes); numbers for a "
                         "recipe that need numpy go into a file of their own: use(\"NAME.pat\")", construct="Import")
        elif isinstance(s, ast.AugAssign):
            self.target(s.target)
            if type(s.op) not in BINOPS:
                self.err("E101", self.src.span(s), "this operator is not known in recipes", "use + - * / ** % //")
            self.expr(s.value)
        elif isinstance(s, ast.AnnAssign):
            self.target(s.target)
            if s.value is not None:
                self.expr(s.value)
        elif isinstance(s, ast.Assign):
            for t in s.targets:
                self.target(t)
            self.expr(s.value)
        elif isinstance(s, ast.Return) and in_def:
            if s.value is None:
                self.err("E103", self.src.keyword_span(s, "return"), "this return gives nothing", "return a value: return <expression>")
            else:
                self.expr(s.value)
        else:
            super().stmt(s, in_def)

    def block(self, body, in_def: bool) -> None:
        for s in body:
            if isinstance(s, ast.FunctionDef):
                self.err("E103", self.src.keyword_span(s, "def"), f"def '{s.name}' stands inside a loop or an if", "define every def at the top level")
            else:
                self.stmt(s, in_def)

    def target(self, t: ast.expr) -> None:
        if isinstance(t, ast.Name):
            self.target_name(t)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                self.target(e)
        elif isinstance(t, ast.Subscript):
            self.expr(t)
        elif isinstance(t, ast.Attribute):
            self.err("E102", self.src.span(t), "cannot assign to an attribute", "outputs are read-only; assign to a new name instead")
        else:
            self.err("E101", self.src.span(t), "only names can be assigned", "write name = value")

    def funcdef(self, f: ast.FunctionDef) -> None:
        span, a = self.src.keyword_span(f, "def"), f.args
        if is_reserved(f.name):
            self.err("E104", span, f"'{f.name}' is a reserved name", "pick another name for the def")
        word = kind_of(f)
        if word:
            self.per_pixel(f, word, span)
            return
        if f.decorator_list:
            self.err("E103", self.src.span(f.decorator_list[0]), f"def '{f.name}' has a decorator", "only @pixel(units=.., out=\"..\") (worked out for every pixel) and @helper (called by those) are known")
        if a.vararg or a.kwarg:
            self.err("E103", self.src.span(a.vararg or a.kwarg), f"def '{f.name}' uses *args or **kwargs", "list every parameter by name, or pass a list")
        for arg in a.posonlyargs + a.args + a.kwonlyargs:
            if is_reserved(arg.arg):
                self.err("E104", self.src.span(arg), f"'{arg.arg}' is a reserved name", "rename the parameter")
        for d in a.defaults + [d for d in a.kw_defaults if d is not None]:
            self.expr(d)
        if not any(isinstance(n, ast.Return) for s in f.body for n in ast.walk(s)):
            self.err("E103", span, f"def '{f.name}' has no return", "end the def with: return <value>")
        loop, self.in_loop = self.in_loop, 0
        for s in f.body:
            self.stmt(s, in_def=True)
        self.in_loop = loop

    def per_pixel(self, f: ast.FunctionDef, word: str, span) -> None:
        """@pixel and @helper functions: their bodies are checked when they are translated (patina/lang/pixel.py)."""
        a = f.args
        d = f.decorator_list[0]
        if len(f.decorator_list) > 1 or isinstance(d, ast.Call) and (d.args or any(k.arg not in ("units", "out") for k in d.keywords)):
            self.err("E103", self.src.span(d), f"@{word} above def '{f.name}' has something it does not know", '@pixel(units=128, out="height id tone"): units is the width in x and y, out names the values it returns')
        if a.vararg or a.kwarg:
            self.err("E103", self.src.span(a.vararg or a.kwarg), f"def '{f.name}' uses *args or **kwargs", "list every parameter by name")
        if word == "pixel" and len(a.posonlyargs + a.args) < 2:
            self.err("E103", span, f"def '{f.name}' runs per pixel: its first two arguments are the place", f"def {f.name}(x, y): ...")
        for k in d.keywords if isinstance(d, ast.Call) else ():
            self.expr(k.value)
        for v in a.defaults + [v for v in a.kw_defaults if v is not None]:
            self.expr(v)

    def expr(self, e: ast.expr) -> None:
        if isinstance(e, ast.BinOp) and type(e.op) in BINOPS:
            self.expr(e.left)
            self.expr(e.right)
        elif isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            self.expr(e.operand)
        elif isinstance(e, ast.IfExp):
            for x in (e.test, e.body, e.orelse):
                self.expr(x)
        elif isinstance(e, (ast.ListComp, ast.GeneratorExp)):
            for g in e.generators:
                self.target(g.target)
                self.expr(g.iter)
                for x in g.ifs:
                    self.expr(x)
            self.expr(e.elt)
        elif isinstance(e, ast.Subscript):
            self.expr(e.value)
            for x in (e.slice.lower, e.slice.upper, e.slice.step) if isinstance(e.slice, ast.Slice) else (e.slice,):
                if x is not None:
                    self.expr(x)
        elif isinstance(e, ast.Compare):
            for x in (e.left, *e.comparators):
                self.expr(x)
        elif isinstance(e, ast.BoolOp):
            for x in e.values:
                self.expr(x)
        elif isinstance(e, ast.JoinedStr):
            for x in e.values:
                if isinstance(x, ast.FormattedValue):
                    self.expr(x.value)
                    if x.format_spec is not None:
                        self.expr(x.format_spec)
        elif isinstance(e, ast.Starred):
            self.expr(e.value)
        else:
            super().expr(e)

    def call(self, c: ast.Call) -> None:
        stars = [a for a in c.args if isinstance(a, ast.Starred)]
        for a in stars:
            self.expr(a.value)
        c2 = ast.copy_location(ast.Call(c.func, [a for a in c.args if a not in stars], c.keywords), c) if stars else c
        super().call(c2)

    def attribute(self, a: ast.Attribute, method: bool = False) -> None:
        v = a.value
        plain = isinstance(v, (ast.Subscript, ast.IfExp, ast.Compare, ast.BoolOp, ast.BinOp, ast.List, ast.JoinedStr)) or \
            isinstance(v, ast.Constant) and isinstance(v.value, str) and method and a.attr in TEXT_METHODS
        if plain and not a.attr.startswith("_"):
            self.expr(v)
        else:
            super().attribute(a, method)


for _t in _LOOSE_EXPR:                                  # the strict hints stay for .asset files
    assert _t in _EXPR_HINTS
assert ast.For in _STMT_HINTS


# --------------------------------------------------------------------------------- numbers, texts and lists while compiling


def _floor(x):
    return math.floor(x)


CONST_FUNCS = {
    "range": lambda *a: list(_range(*a)), "len": len, "int": int, "float": float, "round": round, "str": str, "bool": bool,
    "sum": lambda xs, start=0: _sum(xs, start), "enumerate": lambda xs, start=0: [[i, x] for i, x in enumerate(xs, start)], "zip": lambda *a: [list(t) for t in zip(*a)],
    "sorted": lambda xs, reverse=False: sorted(xs, reverse=reverse), "reversed": lambda xs: list(reversed(xs)), "list": list, "tuple": list, "any": any, "all": all,
    "sqrt": math.sqrt, "cos": math.cos, "tan": math.tan, "exp": math.exp, "log": math.log, "floor": _floor, "ceil": math.ceil,
    "atan2": math.atan2, "hypot": math.hypot, "radians": math.radians, "degrees": math.degrees,
}
NUMBER_NODES = {                                        # nodes that also work on plain numbers, which stay numbers
    "sin": math.sin, "abs": abs, "pow": lambda a, b=2.0: 0.0 if a <= 0 else a ** b, "clamp": lambda x, lo=0.0, hi=1.0: min(max(x, lo), hi),
}
MATH_ONLY = {"asin": math.asin, "acos": math.acos, "atan": math.atan, "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh, "fabs": abs, "log2": math.log2,
             "log10": math.log10, "dist": math.dist, "fmod": math.fmod, "sin": math.sin, "pow": math.pow, "gcd": math.gcd, "isclose": math.isclose, "copysign": math.copysign}
MATH_VALUES = {"pi": math.pi, "tau": math.tau, "e": math.e}
RANDOM_FUNCS = ("seed", "random", "uniform", "randint", "choice", "gauss", "normalvariate", "triangular", "sample", "shuffle", "randrange", "betavariate", "expovariate", "choices")


def _range(*a):
    a = [int(x) if isinstance(x, float) and x == int(x) else x for x in a]
    r = range(*a)
    if len(r) > MAX_STEPS:
        raise ValueError(f"range of more than {MAX_STEPS} numbers")
    return r


def _sum(xs, start):
    for x in xs:
        start = start + x
    return start


class PlainPython:
    """The part of the interpreter that carries out plain Python. ``Interp`` brings eval, err, span, loc, arith, make_node, to_field, ..."""

    steps = 0

    # -------------------------------------------------------------- values to and from Python

    def to_py(self, v):
        """The Python value of a number, text or list; a field or anything else stays the compiler's value."""
        from patina.lang.interp import Const, Seq

        return v.value if isinstance(v, Const) else [self.to_py(x) for x in v.items] if isinstance(v, Seq) else v

    def from_py(self, x, span):
        from patina.lang.interp import Const, Seq, Val

        if isinstance(x, Val):
            return x
        if isinstance(x, (list, tuple)):
            if len(x) > MAX_TEXT:
                raise ValueError("a list that long")
            return Seq([self.from_py(y, span) for y in x], self.loc(span), [span] * len(x))
        if isinstance(x, str) and len(x) > MAX_TEXT:
            raise ValueError("a text that long")
        return Const(x, self.loc(span))

    def _is_field(self, v) -> bool:
        from patina.lang.interp import FIELD_VALS, Node

        return isinstance(v, (Node,) + FIELD_VALS)

    def _step(self, span) -> None:
        from patina.lang.interp import TooBig

        self.steps += 1
        if self.steps > MAX_STEPS:
            raise TooBig("steps", MAX_STEPS, self.loc(span))

    def _plain(self, f, span, what: str, *a, **k):
        """f(*a, **k) as a value of the compiler; what Python says when it does not work"""
        from patina.lang.interp import POISON, Val

        flat = lambda x: any(map(flat, x)) if isinstance(x, list) else isinstance(x, Val)
        if any(flat(x) for x in [*a, *k.values()]) and what not in ("len()", "list()", "tuple()", "enumerate()", "zip()", "reversed()", "random.choice()", "random.sample()",
                                                                     "random.shuffle()", "random.choices()"):
            self.err("E204", span, f"{what} works on numbers, texts and lists, not on a field", "a field has a value per pixel, known only when it is rendered")
            return POISON
        try:
            return self.from_py(f(*a, **k), span)
        except (TypeError, ValueError, ArithmeticError, LookupError) as e:
            self.err("E213", span, f"{what}: {'the number gets too large' if isinstance(e, OverflowError) else e}", None)
            return POISON

    # -------------------------------------------------------------- statements

    def block(self, body, scope, top: bool) -> None:
        for s in body:
            self.stmt(s, scope, top=top)

    def plain_stmt(self, s: ast.stmt, scope, top: bool) -> bool:
        """Carries out s if it is one of the statements of this file."""
        from patina.lang.interp import POISON, Poison, Seq

        self._step(self.span(s))
        if isinstance(s, (ast.Import, ast.ImportFrom)):
            if isinstance(s, ast.ImportFrom):
                for a in s.names:
                    if a.name in MATH_VALUES:
                        scope[a.name] = self.from_py(MATH_VALUES[a.name], self.span(s))
            else:
                for a in s.names:
                    if a.asname:
                        self.module_names[a.asname] = a.name
            return True
        if isinstance(s, ast.Pass):
            return True
        if isinstance(s, ast.AnnAssign):
            if s.value is not None:
                self.put(s.target, self.eval(s.value, scope), scope, top)
            return True
        if isinstance(s, ast.AugAssign):
            load = ast.parse(ast.unparse(s.target), mode="eval").body
            for n in ast.walk(load):
                ast.copy_location(n, s.target)
            old, new = self.eval(load, scope), self.eval(s.value, scope)
            if isinstance(old, Seq) and isinstance(new, Seq) and isinstance(s.op, ast.Add):
                old.items += new.items
                old.spans += new.spans
            else:
                self.put(s.target, self.binary(BINOPS[type(s.op)], old, new, self.span(s), [self.span(s.target), self.span(s.value)]), scope, top)
            return True
        if isinstance(s, ast.If):
            c = self.truth(self.eval(s.test, scope), self.span(s.test), "if")
            if c is not None:
                self.block(s.body if c else s.orelse, scope, top)
            return True
        if isinstance(s, ast.For):
            items = self.items(self.eval(s.iter, scope), self.span(s.iter))
            for x in items if items is not None else ():
                self._step(self.span(s))
                self.put(s.target, x, scope, top)
                try:
                    self.block(s.body, scope, top)
                except Stop as e:
                    if e.kind == "break":
                        return True
                    if e.kind == "return":
                        raise
            if items is None:
                for n in ast.walk(s):                       # one message about the list is enough
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                        scope[n.id] = POISON
            else:
                self.block(s.orelse, scope, top)
            return True
        if isinstance(s, ast.While):
            while (c := self.truth(self.eval(s.test, scope), self.span(s.test), "while")):
                self._step(self.span(s))
                try:
                    self.block(s.body, scope, top)
                except Stop as e:
                    if e.kind == "break":
                        return True
                    if e.kind == "return":
                        raise
            if c is not None:
                self.block(s.orelse, scope, top)
            return True
        if isinstance(s, ast.Break):
            raise Stop("break")
        if isinstance(s, ast.Continue):
            raise Stop("continue")
        if isinstance(s, ast.Return):
            raise Stop("return", self.eval(s.value, scope))
        if isinstance(s, ast.Assign) and (len(s.targets) > 1 or isinstance(s.targets[0], ast.Subscript) or
                                          any(not isinstance(e, ast.Name) for e in getattr(s.targets[0], "elts", []))):
            value = self.eval(s.value, scope)
            for t in s.targets:
                if not isinstance(value, Poison) or isinstance(t, ast.Name):
                    self.put(t, value, scope, top)
            return True
        return False

    def put(self, t: ast.expr, value, scope, top: bool) -> None:
        """t = value, for a name, names with commas, or a place in a list"""
        from patina.lang.interp import POISON, Const, Poison, Seq, _describe

        if isinstance(t, ast.Name):
            self.assign(t, value, scope, top)
        elif isinstance(t, ast.Subscript):
            base, at = self.eval(t.value, scope), self.to_py(self.eval(t.slice, scope))
            if isinstance(base, Seq) and isinstance(at, int) and -len(base.items) <= at < len(base.items):
                base.items[at] = value
            elif not isinstance(base, Poison):
                self.err("E205", self.span(t), "there is no such place in the list", "count from 0; add at the end with name.append(value)")
        else:
            items = self.items(value, self.span(t)) if isinstance(value, (Seq, Const)) else [POISON] * len(t.elts) if isinstance(value, Poison) else None
            if items is None or len(items) != len(t.elts):
                got = f"{len(items)} values" if items is not None else _describe(value)
                self.err("E106", self.span(t), f"cannot unpack {got} into {len(t.elts)} names", "one value per name: a, b = 1, 2")
                items = [POISON] * len(t.elts)
            for n, v in zip(t.elts, items):
                self.put(n, v, scope, top)

    def items(self, v, span) -> list | None:
        from patina.lang.interp import Const, Poison, Seq, _describe

        if isinstance(v, Seq):
            return list(v.items)
        if isinstance(v, Const) and isinstance(v.value, str):
            return [self.from_py(x, span) for x in v.value]
        if not isinstance(v, Poison):
            self.err("E204", span, f"this goes through a list, got {_describe(v)}", "for i in range(5): ... or for x in [a, b, c]: ...")
        return None

    def truth(self, v, span, what: str) -> bool | None:
        from patina.lang.interp import Const, Poison, Seq

        if isinstance(v, Const):
            return bool(v.value)
        if isinstance(v, Seq):
            return bool(v.items)
        if not isinstance(v, Poison):
            self.err("E204", span, f"{what} needs a yes or no that is the same for the whole picture, this one differs per pixel",
                     "per pixel write it in one line: x = a if mask else b, or mix(b, a, mask)")
        return None

    # -------------------------------------------------------------- expressions

    def plain_eval(self, e: ast.expr, scope):
        """The value of e, or None if it is none of the expressions of this file."""
        from patina.lang.interp import POISON, Const, Poison, Seq

        span = self.span(e)
        if isinstance(e, ast.BinOp):
            chain = [e]                                                     # a + b + c + ...: from the left, without going deeper for each
            while isinstance(chain[-1].left, ast.BinOp) and type(chain[-1].left.op) in BINOPS:
                chain.append(chain[-1].left)
            a = self.eval(chain[-1].left, scope)
            for x in reversed(chain):
                a = self.binary(BINOPS[type(x.op)], a, self.eval(x.right, scope), self.span(x), [self.span(x.left), self.span(x.right)])
            return a
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            v = self.eval(e.operand, scope)
            if self._is_field(v):
                return self.arith("sub", [Const(1, self.loc(span)), v], span, [span, span])
            return v if isinstance(v, Poison) else Const(not self.truth(v, span, "not"), self.loc(span))
        if isinstance(e, ast.IfExp):
            c = self.eval(e.test, scope)
            if not self._is_field(c):
                t = self.truth(c, self.span(e.test), "if")
                return POISON if t is None else self.eval(e.body if t else e.orelse, scope)
            a, b = self.eval(e.body, scope), self.eval(e.orelse, scope)     # per pixel: b + (a - b) * mask
            sa, sb = self.span(e.body), self.span(e.orelse)
            return self.arith("add", [b, self.arith("mul", [self.arith("sub", [a, b], span, [sa, sb]), c], span, [sa, self.span(e.test)])], span, [sb, span])
        if isinstance(e, ast.BoolOp):
            both, out = isinstance(e.op, ast.And), None
            for x in e.values:
                v = self.eval(x, scope)
                if isinstance(v, Poison):
                    return v
                if out is not None and (self._is_field(v) or self._is_field(out)):
                    n = [Const(float(bool(q.value)), q.loc) if isinstance(q, Const) else q for q in (out, v)]
                    out = self.arith("mul" if both else "max", n, span, [span, self.span(x)])
                    continue
                if not self._is_field(v) and self.truth(v, span, "and") != both and out is None or out is None and x is e.values[-1]:
                    return v                                                # as in Python: the first that decides it
                if self._is_field(v):
                    out = v
                elif x is e.values[-1]:
                    return v
            return out if out is not None else POISON
        if isinstance(e, ast.Compare):
            out, left = None, self.eval(e.left, scope)
            for op, x in zip(e.ops, e.comparators):
                right = self.eval(x, scope)
                one = self.compare(op, left, right, span)
                if isinstance(one, Poison):
                    return one
                if out is None:
                    out = one
                elif self._is_field(out) or self._is_field(one):
                    n = [Const(float(q.value), q.loc) if isinstance(q, Const) else q for q in (out, one)]
                    out = self.arith("mul", n, span, [span, span])
                else:
                    out = Const(bool(out.value and one.value), self.loc(span))
                left = right
            return out
        if isinstance(e, ast.Subscript):
            return self.subscript(e, scope, span)
        if isinstance(e, ast.JoinedStr):
            return self.text(e, scope, span)
        if isinstance(e, (ast.ListComp, ast.GeneratorExp)):
            out, spans = [], []
            inner = scope.new_child() if hasattr(scope, "new_child") else __import__("collections").ChainMap({}, scope)

            def go(k: int) -> bool:
                if k == len(e.generators):
                    out.append(self.eval(e.elt, inner))
                    spans.append(self.span(e.elt))
                    return True
                g = e.generators[k]
                items = self.items(self.eval(g.iter, inner), self.span(g.iter))
                if items is None:
                    return False
                for x in items:
                    self._step(span)
                    self.put(g.target, x, inner, False)
                    keep = [self.truth(self.eval(q, inner), self.span(q), "if") for q in g.ifs]
                    if None in keep or all(keep) and not go(k + 1):
                        return False
                return True

            return Seq(out, self.loc(span), spans) if go(0) else POISON
        if isinstance(e, (ast.List, ast.Tuple)) and any(isinstance(x, ast.Starred) for x in e.elts):
            out, spans = [], []
            for x in e.elts:
                got = (self.items(self.eval(x.value, scope), self.span(x)) or []) if isinstance(x, ast.Starred) else [self.eval(x, scope)]
                out += got
                spans += [self.span(x)] * len(got)
            return Seq(out, self.loc(span), spans)
        return None

    def binary(self, op: str, a, b, span, spans):
        """a op b: numbers, texts and lists as in Python, fields per pixel"""
        from patina.lang.interp import POISON, Const, Poison, Seq, _is_num

        if isinstance(a, Poison) or isinstance(b, Poison):
            return POISON
        texts = [isinstance(x, Const) and isinstance(x.value, str) and not x.value.startswith("#") for x in (a, b)]
        if isinstance(a, Seq) and isinstance(b, Seq) and op == "add":
            return Seq(a.items + b.items, self.loc(span), a.spans + b.spans)
        if op == "mul" and any(isinstance(x, Seq) for x in (a, b)) or any(texts):
            x, y = self.to_py(a), self.to_py(b)
            if op == "add" and isinstance(x, str) and isinstance(y, str):
                return self._plain(lambda: x + y, span, "+")
            if op == "mul" and isinstance(x, (str, list)) != isinstance(y, (str, list)):
                many, n = (x, y) if isinstance(x, (str, list)) else (y, x)
                if isinstance(n, int) and len(many) * n <= MAX_TEXT:
                    return self.from_py(many * n, span)
        if op in ("add", "sub", "mul", "div"):
            return self.arith(op, [a, b], span, spans)
        if op == "mod" and self._is_field(a) and self._id_field(a) and _is_num(b):          # every third piece: t.id % 3 == 0
            return self.per_id("@pixel(out='mask')\ndef compare(x, y, a, b):\n    return a % b", [a, b], span)
        if _is_num(a) and _is_num(b):
            x, y = a.value, b.value
            if op == "pow" and (abs(y) > 1024 or abs(x) > 1e9 and abs(y) > 32):
                x = float(x)
            f = {"pow": lambda: x ** y, "mod": lambda: x % y, "floordiv": lambda: x // y}[op]
            r = self._plain(f, span, {"pow": "**", "mod": "%", "floordiv": "//"}[op])
            if isinstance(r, Const) and (isinstance(r.value, complex) or isinstance(r.value, float) and not math.isfinite(r.value)):
                self.err("E210", span, "this number is infinite or not real", "keep constants finite")
                return POISON
            return r
        if op == "pow":
            if not _is_num(b):
                self.err("E204", spans[1], "the exponent of ** is one number for the whole picture", "for a fixed base: exp-like curves with x.curve([...])")
                return POISON
            if b.value == 2:
                return self.arith("mul", [a, a], span, [spans[0], spans[0]])
            return self.apply("pow", [a, b], span)
        if op == "mod" and _is_num(b):
            return self.apply("mod", [a, b], span)
        d = self.arith("div", [a, b], span, spans)                          # the whole part of a / b
        whole = d if isinstance(d, Poison) else self.arith("sub", [d, self.apply("fract", [d], span)], span, [span, span])
        return whole if op == "floordiv" else self.arith("sub", [a, self.arith("mul", [whole, b], span, [span, spans[1]])], span, [spans[0], span])

    def apply(self, node: str, args: list, span):
        if self.sig(node) is None:                                          # a registry without it (tests, old versions)
            from patina.lang.interp import POISON
            self.err("E212", span, f"this needs the node {node}(), which is not available", None)
            return POISON
        return self.node_call(self.sig(node), [(v, span) for v in args], {}, span, span)

    def _id_field(self, v) -> bool:
        return self._for_pixel(v)[1] == "Id"

    def compare_ids(self, op, a, b, span):
        """t.id == 3, t.id != s.id, t.id in [3, 5]: a mask. None: not possible this way"""
        kinds = [self._for_pixel(v)[0] for v in (a, b)]
        text = {ast.Eq: "return a == b", ast.NotEq: "return a != b", ast.Lt: "return a < b", ast.LtE: "return a <= b", ast.Gt: "return a > b", ast.GtE: "return a >= b",
                ast.In: "for v in b:\n        if a == v:\n            return 1\n    return 0", ast.NotIn: "for v in b:\n        if a == v:\n            return 0\n    return 1"}.get(type(op))
        if text is None or kinds != ["field", "table"] and isinstance(op, (ast.In, ast.NotIn)) or "table" in kinds and not isinstance(op, (ast.In, ast.NotIn)) or "other" in kinds:
            return None
        return self.per_id(f"@pixel(out='mask')\ndef compare(x, y, a, b):\n    {text}", [a, b], span)

    def per_id(self, text: str, args, span):
        from patina.lang.interp import PixelDef

        return self.own_call(PixelDef(ast.parse(text).body[0], [], "compare", "pixel", {"out": (self.text_const("mask", span), span)}), [(v, span) for v in args], [], span, span)

    def text_const(self, text: str, span):
        from patina.lang.interp import Const

        return Const(text, self.loc(span))

    def compare(self, op, a, b, span):
        from patina.lang.interp import POISON, Const, Poison

        if isinstance(a, Poison) or isinstance(b, Poison):
            return POISON
        if not self._is_field(a) and not self._is_field(b):
            f = {ast.Gt: lambda x, y: x > y, ast.GtE: lambda x, y: x >= y, ast.Lt: lambda x, y: x < y, ast.LtE: lambda x, y: x <= y, ast.Eq: lambda x, y: x == y,
                 ast.NotEq: lambda x, y: x != y, ast.In: lambda x, y: x in y, ast.NotIn: lambda x, y: x not in y, ast.Is: lambda x, y: x is y, ast.IsNot: lambda x, y: x is not y}
            return self._plain(f[type(op)], span, "this comparison", self.to_py(a), self.to_py(b))
        if any(self._is_field(v) and self._id_field(v) for v in (a, b)):
            got = self.compare_ids(op, a, b, span)
            if got is not None:
                return got
        if isinstance(op, (ast.In, ast.NotIn, ast.Is, ast.IsNot)):
            self.err("E204", span, "a field cannot be looked up in a list", "compare it: a > b, a == 3")
            return POISON
        if isinstance(op, (ast.Lt, ast.LtE)):
            a, b = b, a
        d = self.arith("sub", [a, b], span, [span, span])                   # a mask: 1 where it is so
        if isinstance(d, Poison):
            return d
        if self.sig("threshold") is None:
            return self.apply("threshold", [d], span)
        limit = lambda x, v: self.node_call(self.sig("threshold"), [(x, span)], [("level", Const(v, self.loc(span)), span, span)], span, span)
        if isinstance(op, (ast.Eq, ast.NotEq)):
            other = limit(self.apply("abs", [d], span), 1e-4)
            return other if isinstance(op, ast.NotEq) else self.arith("sub", [Const(1, self.loc(span)), other], span, [span, span])
        return limit(d, 1e-6 if isinstance(op, (ast.Gt, ast.Lt)) else 0.0)

    def subscript(self, e: ast.Subscript, scope, span):
        from patina.lang.interp import POISON, Const, Poison, Seq, _describe

        base = self.eval(e.value, scope)
        if isinstance(base, Poison):
            return POISON
        if isinstance(e.slice, ast.Slice):
            at = slice(*(None if x is None else self.to_py(self.eval(x, scope)) for x in (e.slice.lower, e.slice.upper, e.slice.step)))
        else:
            at = self.to_py(self.eval(e.slice, scope))
        if isinstance(at, float) and at == int(at):
            at = int(at)
        if self._is_field(base) and at in (0, 1, 2):
            return self.channel(base, "rgb"[at], span) or self.err("E204", span, "only a colour field has parts [0], [1], [2]", None) or POISON
        if not isinstance(at, (int, slice)):
            self.err("E204", span, "a place in a list is a whole number", "count from 0: names[0]")
            return POISON
        if isinstance(base, Const) and isinstance(base.value, str):
            return self._plain(lambda: base.value[at], span, "[...]")
        if not isinstance(base, Seq):
            self.err("E204", span, f"{_describe(base)} has no places [...]", "only lists do")
            return POISON
        try:
            got = base.items[at]
        except (IndexError, TypeError, ValueError):
            self.err("E205", span, f"there is no place {at} in a list of {len(base.items)}", "the first is [0], the last [-1]")
            return POISON
        return Seq(got, self.loc(span), base.spans[at]) if isinstance(at, slice) else got

    def text(self, e: ast.JoinedStr, scope, span):
        from patina.lang.interp import POISON, Const, Poison

        out = []
        for x in e.values:
            if isinstance(x, ast.Constant):
                out.append(str(x.value))
                continue
            v = self.eval(x.value, scope)
            if isinstance(v, Poison):
                return POISON
            if self._is_field(v):
                self.err("E204", self.span(x.value) if hasattr(x.value, "lineno") else span, "a field cannot stand in a text", "texts hold numbers known while compiling")
                return POISON
            spec = self.text(x.format_spec, scope, span) if x.format_spec is not None else Const("", self.loc(span))
            if isinstance(spec, Poison):
                return POISON
            if re.search(r"\d{4,}", spec.value):
                self.err("E205", span, "a text that wide is not needed", None)
                return POISON
            one = self._plain(lambda: format(repr(self.to_py(v)) if x.conversion == 114 else self.to_py(v), spec.value), span, "f\"...\"")
            if isinstance(one, Poison):
                return POISON
            out.append(one.value)
        return self.from_py("".join(out), span)

    def channel(self, v, name: str, span):
        """.r .g .b of a colour field"""
        from patina.lang.interp import Node, Out, field_type

        v = Out(v, v.default_output) if isinstance(v, Node) else v
        if field_type(v) != "Color":
            return None
        return Out(self.make_node(self.sig("split"), {"x": v}, {}, span), name)

    # -------------------------------------------------------------- calls

    def plain_call(self, c: ast.Call, scope, span):
        """Functions of plain Python, math.x(...), random.x(...), methods of texts and lists. None: not one of them."""
        from patina.lang.interp import POISON, Const, Poison, Seq

        f = c.func
        if isinstance(f, ast.Attribute):
            mod = f.value.id if isinstance(f.value, ast.Name) and f.value.id not in scope else None
            mod = self.module_names.get(mod, mod)
            if mod in MODULES:
                name = f.attr
                a, k, bad = self._py_args(c, scope)
                if bad:
                    return POISON
                if mod == "random" and name in RANDOM_FUNCS:
                    if name in ("sample", "choices", "shuffle") or not any(self._is_field(x) for x in a):
                        if name == "shuffle":
                            seq = self.eval(c.args[0], scope)
                            self.random.shuffle(seq.items) if isinstance(seq, Seq) else None
                            return Const(None, self.loc(span))
                        return self._plain(getattr(self.random, name), span, f"random.{name}()", *a, **k)
                if mod == "math" and (name in MATH_ONLY or name in CONST_FUNCS or name in NUMBER_NODES):
                    if any(self._is_field(x) for x in a):
                        return self._field_math(name, a, span)
                    return self._plain(MATH_ONLY.get(name) or CONST_FUNCS.get(name) or NUMBER_NODES[name], span, f"math.{name}()", *a, **k)
                self.err("E201", self.span(f), f"there is no {mod}.{name} here", "known: " + ", ".join(RANDOM_FUNCS if mod == "random" else sorted({*MATH_ONLY, *MATH_VALUES, "sqrt", "cos",
                                                                                                                                                 "tan", "exp", "log", "floor", "ceil"})))
                return POISON
            if f.attr not in TEXT_METHODS + LIST_METHODS:
                return None
            base = self.eval(f.value, scope)
            if isinstance(base, Seq) and f.attr in LIST_METHODS and len(c.args) == 1:
                v, s = self.eval(c.args[0], scope), self.span(c.args[0])
                new = [v] if f.attr == "append" else self.items(v, s) or []
                base.items += new
                base.spans += [s] * len(new)
                return Const(None, self.loc(span))
            if isinstance(base, Const) and isinstance(base.value, str) and f.attr in TEXT_METHODS:
                a, k, bad = self._py_args(c, scope)
                if not bad and f.attr == "replace" and len(a) > 1 and base.value.count(str(a[0])) * len(str(a[1])) > MAX_TEXT:
                    bad = True
                return POISON if bad else self._plain(getattr(base.value, f.attr), span, f".{f.attr}()", *a, **k)
            return POISON if isinstance(base, Poison) else None
        name = f.id
        if name in CONST_FUNCS and self.sig(name) is None or name in NUMBER_NODES:
            a, k, bad = self._py_args(c, scope)
            if any(self._is_field(x) for x in [*a, *k.values()]) and name not in ("len", "list", "tuple", "enumerate", "zip", "reversed"):
                return None if name in NUMBER_NODES else self._field_math(name, a, span)
            if name in NUMBER_NODES and (bad or not a or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in [*a, *k.values()])):
                return None                                                 # the node says what is wrong
            return POISON if bad else self._plain(CONST_FUNCS.get(name) or NUMBER_NODES[name], span, f"{name}()", *a, **k)
        if name in ("min", "max") and len(c.args) == 1 and not c.keywords and not isinstance(c.args[0], ast.Starred):
            v = self.eval(c.args[0], scope)                                 # min([a, b, c])
            if isinstance(v, Seq) and v.items:
                out = v.items[0]
                for x in v.items[1:]:
                    out = self.arith(name, [out, x], span, [span, span])
                return out
        return None

    def _py_args(self, c: ast.Call, scope):
        from patina.lang.interp import Poison

        vals = []
        for x in c.args:
            vals += (self.items(self.eval(x.value, scope), self.span(x)) or []) if isinstance(x, ast.Starred) else [self.eval(x, scope)]
        kws = {k.arg: self.eval(k.value, scope) for k in c.keywords}
        bad = any(isinstance(v, Poison) for v in [*vals, *kws.values()])
        return [self.to_py(v) for v in vals], {k: self.to_py(v) for k, v in kws.items()}, bad

    def _field_math(self, name: str, a: list, span):
        """sqrt, cos, floor, ... of a field"""
        from patina.lang.interp import POISON, Const

        x, n = a[0], lambda v: Const(v, self.loc(span))
        two = [span, span]
        if name == "sqrt":
            return self.apply("pow", [x, n(0.5)], span)
        if name in ("sin", "abs", "fabs"):
            return self.apply("abs" if name != "sin" else "sin", [x], span)
        if name == "cos":
            return self.apply("sin", [self.arith("add", [x, n(math.pi / 2)], span, two)], span)
        if name == "tan":
            return self.arith("div", [self._field_math("sin", [x], span), self._field_math("cos", [x], span)], span, two)
        if name in ("floor", "int"):
            return self.arith("sub", [x, self.apply("fract", [x], span)], span, two)
        if name == "ceil":
            return self.arith("neg", [self._field_math("floor", [self.arith("neg", [x], span, [span])], span)], span, [span])
        if name == "round":
            return self._field_math("floor", [self.arith("add", [x, n(0.5)], span, two)], span)
        if name == "hypot" and len(a) == 2:
            return self._field_math("sqrt", [self.arith("add", [self.arith("mul", [q, q], span, two) for q in a], span, two)], span)
        if name == "float":
            return x
        if name == "pow" and len(a) == 2:
            return self.binary("pow", x, self.from_py(a[1], span), span, two)
        self.err("E204", span, f"{name}() works on numbers, not on a field", "on a field: sqrt, sin, cos, tan, abs, floor, ceil, round, hypot, pow, min, max; any other curve: x.curve([...])")
        return POISON
