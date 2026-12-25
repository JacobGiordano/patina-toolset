"""Recipe parsing: Python's `ast`, then a whitelist walk (internals 8.1, E1xx).

Recipes are never passed to `eval` or `exec`. Anything outside the whitelist is a diagnostic with a
hint, and the walk collects every violation in one pass. It does not descend into a rejected
construct, so one bad loop gives one diagnostic, not one per line inside it.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from patina.core.diagnostics import Diagnostic, Span

# Built-ins that could run code or reach the host; never usable, never assignable.
RESERVED_NAMES = frozenset(
    {
        "eval", "exec", "compile", "open", "globals", "locals", "vars", "getattr", "setattr",
        "delattr", "hasattr", "input", "breakpoint", "exit", "quit", "help", "type", "object",
        "super", "memoryview", "classmethod", "staticmethod", "property", "dir", "print",
    }
)


def is_reserved(name: str) -> bool:
    return name.startswith("__") or name in RESERVED_NAMES


class Source:
    """Recipe text plus byte-offset to code-point column conversion."""

    def __init__(self, text: str, file: str):
        self.text = text
        self.file = file
        self.lines = text.splitlines()
        self._bytes = [ln.encode("utf-8") for ln in self.lines]

    def col(self, line: int, byte_col: int) -> int:
        """1-based code-point column from a 0-based UTF-8 byte offset on a 1-based line."""
        if 1 <= line <= len(self._bytes):
            return len(self._bytes[line - 1][:byte_col].decode("utf-8", errors="replace")) + 1
        return byte_col + 1

    def span(self, node: ast.AST) -> Span:
        line = node.lineno
        end_line = getattr(node, "end_lineno", None) or line
        end_col = getattr(node, "end_col_offset", None)
        if end_col is None:
            end_col = node.col_offset
        return (line, self.col(line, node.col_offset), end_line, self.col(end_line, end_col))

    def keyword_span(self, node: ast.AST, keyword: str) -> Span:
        """Span of the leading keyword of a compound statement (`for`, `if`, `def`, ...)."""
        line, col = node.lineno, self.col(node.lineno, node.col_offset)
        return (line, col, line, col + len(keyword))


@dataclass
class Parsed:
    source: Source
    tree: ast.Module | None
    diagnostics: list[Diagnostic] = field(default_factory=list)


_STMT_HINTS: dict[type, tuple[str, str, str]] = {
    # type -> (keyword for the span, message, hint)
    ast.For: ("for", "loops are not allowed in recipes", "use scatter() for repeated stamps, or a def you call several times"),
    ast.AsyncFor: ("async", "loops are not allowed in recipes", "use scatter() for repeated stamps, or a def you call several times"),
    ast.While: ("while", "loops are not allowed in recipes", "use scatter() for repeated stamps, or a def you call several times"),
    ast.If: ("if", "conditionals are not allowed in recipes", "blend between values with mix(a, b, mask), or pick one value and remove the other"),
    ast.Import: ("import", "imports are not allowed in recipes", "every node is already available; list them with `patina nodes`"),
    ast.ImportFrom: ("from", "imports are not allowed in recipes", "every node is already available; list them with `patina nodes`"),
    ast.With: ("with", "'with' blocks are not allowed in recipes", "write plain assignments"),
    ast.AsyncWith: ("async", "'with' blocks are not allowed in recipes", "write plain assignments"),
    ast.Try: ("try", "try/except is not allowed in recipes", "recipes cannot fail at run time; remove it"),
    ast.TryStar: ("try", "try/except is not allowed in recipes", "recipes cannot fail at run time; remove it"),
    ast.Raise: ("raise", "'raise' is not allowed in recipes", "remove it"),
    ast.Assert: ("assert", "'assert' is not allowed in recipes", "remove it; `patina check` validates the recipe"),
    ast.Delete: ("del", "'del' is not allowed in recipes", "remove it; unused names cost nothing"),
    ast.Global: ("global", "'global' is not allowed in recipes", "a def can read top-level names without it"),
    ast.Nonlocal: ("nonlocal", "'nonlocal' is not allowed in recipes", "remove it"),
    ast.ClassDef: ("class", "classes are not allowed in recipes", "use a def that returns a value"),
    ast.AsyncFunctionDef: ("async", "async functions are not allowed in recipes", "use a plain def"),
    ast.Pass: ("pass", "'pass' is not allowed in recipes", "remove it"),
    ast.Break: ("break", "'break' is not allowed in recipes", "remove it"),
    ast.Continue: ("continue", "'continue' is not allowed in recipes", "remove it"),
    ast.Match: ("match", "'match' is not allowed in recipes", "blend between values with mix(a, b, mask)"),
    ast.TypeAlias: ("type", "type aliases are not allowed in recipes", "remove it"),
}

_EXPR_HINTS: dict[type, tuple[str, str]] = {
    ast.IfExp: ("conditional expressions are not allowed in recipes", "blend with mix(a, b, mask), or threshold(x, t) for a hard switch"),
    ast.Lambda: ("lambdas are not allowed in recipes", "use a def with a single return"),
    ast.ListComp: ("comprehensions are not allowed in recipes", "write the list out, or use scatter() for many copies"),
    ast.SetComp: ("comprehensions are not allowed in recipes", "write the list out, or use scatter() for many copies"),
    ast.DictComp: ("comprehensions are not allowed in recipes", "write the list out, or use scatter() for many copies"),
    ast.GeneratorExp: ("comprehensions are not allowed in recipes", "write the list out, or use scatter() for many copies"),
    ast.Subscript: ("indexing with [...] is not allowed in recipes", "use named outputs such as panels.height; lists cannot be indexed"),
    ast.Compare: ("comparisons are not allowed in recipes", "use threshold(x, t) for a hard edge or smoothstep(x, lo, hi) for a soft one"),
    ast.BoolOp: ("'and'/'or' are not allowed in recipes", "combine masks with a * b (both) or max(a, b) (either)"),
    ast.Dict: ("dictionaries are not allowed in recipes", "pass keyword arguments instead"),
    ast.Set: ("sets are not allowed in recipes", "use a list [a, b]"),
    ast.JoinedStr: ("f-strings are not allowed in recipes", "write the string out"),
    ast.NamedExpr: ("':=' is not allowed in recipes", "assign on its own line: name = value"),
    ast.Starred: ("'*' unpacking is not allowed in recipes", "pass the arguments one by one"),
    ast.Await: ("'await' is not allowed in recipes", "remove it"),
    ast.Yield: ("'yield' is not allowed in recipes", "use return"),
    ast.YieldFrom: ("'yield' is not allowed in recipes", "use return"),
}
if hasattr(ast, "TemplateStr"):  # Python 3.14+
    _EXPR_HINTS[ast.TemplateStr] = ("template strings are not allowed in recipes", "write the string out")

_BINOP_HINTS: dict[type, tuple[str, str]] = {
    ast.Pow: ("'**' is not allowed in recipes", "use pow(x, exponent) for fields, or write the number out"),
    ast.Mod: ("'%' is not allowed in recipes", "use repeat(n) or a pattern node for repetition"),
    ast.FloorDiv: ("'//' is not allowed in recipes", "use / ; integer parameters take whole numbers directly"),
    ast.MatMult: ("'@' is not allowed in recipes", "use * for multiplication"),
    ast.LShift: ("bit operators are not allowed in recipes", "use + - * / on fields and numbers"),
    ast.RShift: ("bit operators are not allowed in recipes", "use + - * / on fields and numbers"),
    ast.BitAnd: ("bit operators are not allowed in recipes", "combine masks with a * b (both) or max(a, b) (either)"),
    ast.BitOr: ("bit operators are not allowed in recipes", "combine masks with a * b (both) or max(a, b) (either)"),
    ast.BitXor: ("bit operators are not allowed in recipes", "use difference blending: blend(a, b, mode=\"difference\")"),
}

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)


class _Whitelist:
    def __init__(self, src: Source):
        self.src = src
        self.diags: list[Diagnostic] = []

    def err(self, code: str, span: Span, message: str, hint: str | None = None, **data) -> None:
        self.diags.append(Diagnostic(code, message, hint, self.src.file, span, data=data or None))

    # ------------------------------------------------------------------ statements

    def module(self, tree: ast.Module) -> None:
        for stmt in tree.body:
            self.stmt(stmt, in_def=False)

    def stmt(self, s: ast.stmt, in_def: bool) -> None:
        if isinstance(s, ast.Assign):
            self.assign(s)
        elif isinstance(s, ast.Expr):
            v = s.value
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                return  # a string on its own line is a comment / docstring
            if isinstance(v, ast.Call) or type(v) in _EXPR_HINTS or isinstance(v, ast.BinOp):
                self.expr(v)
            else:
                self.err("E101", self.src.span(s), "an expression on its own line does nothing",
                         "assign it to a name (x = ...) or remove it")
        elif isinstance(s, ast.FunctionDef):
            if in_def:
                self.err("E103", self.src.keyword_span(s, "def"), f"def '{s.name}' is nested inside another def",
                         "define every def at the top level")
            else:
                self.funcdef(s)
        elif isinstance(s, ast.Return):
            self.err("E101", self.src.keyword_span(s, "return"), "'return' outside a def",
                     "return only ends a def; at the top level, assign the value to a name")
        elif isinstance(s, ast.AugAssign):
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}.get(type(s.op), "op")
            name = s.target.id if isinstance(s.target, ast.Name) else "x"
            self.err("E101", self.src.span(s), f"augmented assignment ('{op}=') is not allowed in recipes",
                     f"write {name} = {name} {op} ...")
        elif isinstance(s, ast.AnnAssign):
            self.err("E101", self.src.span(s), "type annotations are not allowed in recipes",
                     "write a plain assignment: name = value")
        elif type(s) in _STMT_HINTS:
            kw, msg, hint = _STMT_HINTS[type(s)]
            self.err("E101", self.src.keyword_span(s, kw), msg, hint, construct=type(s).__name__)
        else:  # pragma: no cover - future syntax
            self.err("E101", self.src.span(s), f"'{type(s).__name__}' statements are not allowed in recipes")

    def assign(self, s: ast.Assign) -> None:
        if len(s.targets) != 1:
            self.err("E101", self.src.span(s), "chained assignment (a = b = ...) is not allowed in recipes",
                     "assign each name on its own line")
            return
        t = s.targets[0]
        ok = True
        if isinstance(t, ast.Name):
            ok = self.target_name(t)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                if isinstance(e, ast.Name):
                    ok = self.target_name(e) and ok
                elif isinstance(e, ast.Starred):
                    self.err("E101", self.src.span(e), "'*' unpacking is not allowed in recipes",
                             "unpack a fixed number of names: a, b = 1, 2")
                    ok = False
                else:
                    self.err("E101", self.src.span(e), "only plain names can be assigned",
                             "write name = value")
                    ok = False
        elif isinstance(t, ast.Attribute):
            self.err("E102", self.src.span(t), "cannot assign to an attribute",
                     "outputs are read-only; assign to a new name instead")
            ok = False
        elif isinstance(t, ast.Subscript):
            self.err("E101", self.src.span(t), "cannot assign to an index",
                     "assign to a new name instead")
            ok = False
        else:
            self.err("E101", self.src.span(t), "only plain names can be assigned", "write name = value")
            ok = False
        self.expr(s.value)
        del ok

    def target_name(self, n: ast.Name) -> bool:
        if is_reserved(n.id):
            self.err("E104", self.src.span(n), f"'{n.id}' is a reserved name", "pick another name")
            return False
        return True

    def funcdef(self, f: ast.FunctionDef) -> None:
        span = self.src.keyword_span(f, "def")
        if is_reserved(f.name):
            self.err("E104", span, f"'{f.name}' is a reserved name", "pick another name for the def")
        if f.decorator_list:
            self.err("E103", self.src.span(f.decorator_list[0]), f"def '{f.name}' has a decorator",
                     "remove the decorator")
        if getattr(f, "type_params", None):
            self.err("E103", span, f"def '{f.name}' has type parameters", "remove them")
        a = f.args
        if a.vararg or a.kwarg:
            bad = a.vararg or a.kwarg
            self.err("E103", self.src.span(bad), f"def '{f.name}' uses *args or **kwargs",
                     "list every parameter by name")
        if a.kwonlyargs:
            self.err("E103", self.src.span(a.kwonlyargs[0]), f"def '{f.name}' has keyword-only parameters",
                     "drop the '*' marker; any parameter can be passed by keyword")
        for arg in a.posonlyargs + a.args:
            if arg.annotation is not None:
                self.err("E103", self.src.span(arg.annotation), "type annotations are not allowed in recipes",
                         "drop the annotation")
            if is_reserved(arg.arg):
                self.err("E104", self.src.span(arg), f"'{arg.arg}' is a reserved name", "rename the parameter")
        if f.returns is not None:
            self.err("E103", self.src.span(f.returns), "type annotations are not allowed in recipes",
                     "drop the return annotation")
        for d in a.defaults:
            self.expr(d)
        body = list(f.body)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            body = body[1:]  # docstring
        returns = [s for s in body if isinstance(s, ast.Return)]
        if not returns:
            self.err("E103", span, f"def '{f.name}' has no return",
                     "end the def with: return <value>")
        elif len(returns) > 1:
            self.err("E103", self.src.keyword_span(returns[1], "return"),
                     f"def '{f.name}' has more than one return",
                     "keep a single return as the last line of the def")
        elif body[-1] is not returns[0]:
            self.err("E103", self.src.keyword_span(returns[0], "return"),
                     f"def '{f.name}' has statements after its return",
                     "make the return the last line of the def")
        for s in body:
            if isinstance(s, ast.Return):
                if s.value is None:
                    self.err("E103", self.src.keyword_span(s, "return"), f"def '{f.name}' returns nothing",
                             "return a value: return <expression>")
                else:
                    self.expr(s.value)
            elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
                continue
            elif isinstance(s, (ast.Assign, ast.FunctionDef)) or type(s) in _STMT_HINTS \
                    or isinstance(s, (ast.AugAssign, ast.AnnAssign)):
                self.stmt(s, in_def=True)
            else:
                self.err("E103", self.src.span(s), f"def '{f.name}' may only hold assignments and one return",
                         "move the expression into an assignment or the return")

    # ------------------------------------------------------------------ expressions

    def expr(self, e: ast.expr) -> None:
        if isinstance(e, ast.Constant):
            v = e.value
            if v is None or isinstance(v, (bool, int, float, str)):
                return
            kind = {bytes: "bytes literals", complex: "complex numbers"}.get(type(v), "this literal")
            self.err("E101", self.src.span(e), f"{kind} are not allowed in recipes",
                     "use numbers, strings, hex colours, lists and tuples")
        elif isinstance(e, ast.Name):
            if is_reserved(e.id):
                hint = ("recipes are never executed as Python; there is no eval/exec"
                        if e.id in ("eval", "exec", "compile") else "pick another name")
                self.err("E104", self.src.span(e), f"'{e.id}' is a reserved name", hint)
        elif isinstance(e, ast.Call):
            self.call(e)
        elif isinstance(e, ast.Attribute):
            self.attribute(e)
        elif isinstance(e, ast.BinOp):
            if isinstance(e.op, _ALLOWED_BINOPS):
                self.expr(e.left)
                self.expr(e.right)
            else:
                msg, hint = _BINOP_HINTS.get(type(e.op), ("this operator is not allowed in recipes", "use + - * /"))
                self.err("E101", self.src.span(e), msg, hint)
        elif isinstance(e, ast.UnaryOp):
            if isinstance(e.op, (ast.USub, ast.UAdd)):
                self.expr(e.operand)
            elif isinstance(e.op, ast.Not):
                self.err("E101", self.src.span(e), "'not' is not allowed in recipes", "use 1 - mask to invert a mask")
            else:
                self.err("E101", self.src.span(e), "'~' is not allowed in recipes", "use invert(x) or 1 - x")
        elif isinstance(e, (ast.List, ast.Tuple)):
            for x in e.elts:
                self.expr(x)
        elif type(e) in _EXPR_HINTS:
            msg, hint = _EXPR_HINTS[type(e)]
            self.err("E101", self.src.span(e), msg, hint, construct=type(e).__name__)
        else:  # pragma: no cover - future syntax
            self.err("E101", self.src.span(e), f"'{type(e).__name__}' is not allowed in recipes")

    def call(self, c: ast.Call) -> None:
        f = c.func
        if isinstance(f, ast.Name):
            self.expr(f)
        elif isinstance(f, ast.Attribute):
            self.attribute(f, method=True)
        else:
            self.err("E101", self.src.span(f), "only named functions can be called",
                     "call a node or def by name: name(...), or chain it: x.name(...)")
        for a in c.args:
            if isinstance(a, ast.Starred):
                self.err("E101", self.src.span(a), "'*' unpacking is not allowed in recipes",
                         "pass the arguments one by one")
            else:
                self.expr(a)
        for k in c.keywords:
            if k.arg is None:
                self.err("E101", self.src.span(k), "'**' unpacking is not allowed in recipes",
                         "pass keyword arguments one by one")
            else:
                if k.arg.startswith("_"):
                    self.err("E102", self.src.span(k), f"'{k.arg}' is not a valid parameter name",
                             "parameter names never start with an underscore")
                self.expr(k.value)

    def attribute(self, a: ast.Attribute, method: bool = False) -> None:
        if a.attr.startswith("_"):
            self.err("E102", self.src.span(a), f"attribute '{a.attr}' is not allowed",
                     "only named outputs (x.height) and method chains (x.levels(...)) are allowed")
            return
        v = a.value
        if isinstance(v, (ast.Name, ast.Call, ast.Attribute)):
            self.expr(v)
            return
        what = "a number" if isinstance(v, ast.Constant) and isinstance(v.value, (int, float)) else \
            "a string" if isinstance(v, ast.Constant) and isinstance(v.value, str) else \
            "a list or tuple" if isinstance(v, (ast.List, ast.Tuple)) else "this expression"
        if isinstance(v, ast.BinOp) and method:
            # (a + b).levels(...) is a method chain on an arithmetic result: allowed
            self.expr(v)
            return
        if isinstance(v, ast.UnaryOp) and method:
            self.expr(v)
            return
        self.err("E102", self.src.span(a), f"attribute access on {what} is not allowed",
                 "attributes are for named outputs (x.height) and method chains (x.levels(...))")


def parse(text: str, file: str = "<recipe>", base=None, nested: bool = False, plain: bool = False) -> Parsed:
    """``base``: the recipe's folder, for use("file.pat"); ``nested``: this is such a file; ``plain``: loops, if, lists, ... are allowed (patina.lang.plain)."""
    src = Source(text, file)
    try:
        tree = ast.parse(text, filename=file, mode="exec", type_comments=False)
    except SyntaxError as e:
        line = e.lineno or 1
        col = e.offset or 1
        end_line = e.end_lineno or line
        end_col = e.end_offset or col
        if (end_line, end_col) <= (line, col):
            end_line, end_col = line, col + 1
        msg = e.msg or "invalid syntax"
        hint = None
        if isinstance(e, IndentationError):
            hint = "only the body of a def is indented; top-level lines start in column 1"
        elif "never closed" in msg or "unmatched" in msg or "does not match" in msg:
            hint = "check that every ( [ and quote is closed"
        elif "Perhaps you forgot a comma" in msg:
            hint = "separate arguments and list items with commas"
        return Parsed(src, None, [Diagnostic("E100", f"syntax error: {msg}", hint, file,
                                             (line, col, end_line, end_col))])
    except (ValueError, RecursionError, MemoryError) as e:
        what = "the recipe nests too deeply" if isinstance(e, RecursionError) else str(e)
        return Parsed(src, None, [Diagnostic("E100", f"syntax error: {what}", None, file, (1, 1, 1, 1))])
    wl = _Whitelist(src)
    if plain:
        from patina.lang.plain import Loose
        wl = Loose(src)
    try:
        wl.module(tree)
    except RecursionError:
        wl.diags.append(Diagnostic("E100", "syntax error: the recipe nests too deeply", None, file, (1, 1, 1, 1)))
    if not nested:
        from patina.lang.use import expand
        wl.diags += expand(src, tree, Path(base) if base is not None else None, partial(parse, plain=plain))
    return Parsed(src, tree, wl.diags)
