"""@pixel: a function of the recipe that is worked out for every pixel, on the graphics card.

    rows = [(0, 20, 31, 64), (31, 20, 66, 64)]

    @pixel(units=128, out="height id edge")
    def slabs(x, y):
        edge, me = -9, 0
        for i, (x0, y0, x1, y1) in enumerate(rows):
            side = min(x - x0, x1 - x, y - y0, y1 - y) + 0.5 * fbm(x, y, 3, 3, i)
            if side > edge:
                edge, me = side, i + 1
        return edge.clamp(-1, 2), me, edge

    s = slabs()                                     # s.height, s.id, s.edge: fields like those of any node

The body is ordinary Python with numbers: assignments, if, for, while, comparisons, tables. A name may hold several numbers, a colour, a place, a row of a
list; + - * / mix clamp and the like then work number by number. It is translated (never executed) into one WGSL shader. Names of the
recipe can be used inside: numbers and lists of numbers become part of the shader, fields (m_tone, w.grime) are read at this pixel. ``@helper`` marks a
function that @pixel functions call; READY holds some that are always there.

The shader travels in the IR (``own``: name -> WGSL, inputs, outputs), so an IR runs wherever it is loaded; the name holds the hash of the shader.
Numbers and lists of the recipe are not built into the shader but sent along (parameter ``numbers``): a graphics driver can need half a minute for a long new
shader, and turning a knob or adding a row to a table must not cost that.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

LIB = """
var<private> px_texel: f32;
var<private> px_units: f32;
var<private> px_tall: f32;
var<private> px_seed: u32;
var<private> px_zero: f32;          // always 0, but the compiler does not know: it would write out every octave of every noise
fn px_rnd(i: f32, j: f32, s: f32) -> f32 { return u01(hash2(hash_seed(px_seed, u32(i32(floor(s)))), u32(i32(floor(i))), u32(i32(floor(j))))); }
fn px_floordiv(a: i32, b: i32) -> i32 { let q = a / b; let r = a - b * q; return q - select(0, 1, r != 0 && ((r < 0) != (b < 0))); }        // no %: with a negative number its result is undefined on some cards
fn px_grad(i: i32, j: i32, k: u32, x: f32, y: f32) -> f32 { let a = u01(hash2(k, u32(i), u32(j))) * 6.2831853; return cos(a) * x + sin(a) * y; }
// one lattice of gradients. It repeats by a and by b, the steps to the right and down that lead back to the same place of the picture
fn px_corner(i: i32, j: i32, a: vec2<i32>, b: vec2<i32>) -> vec2<i32> {
    let det = a.x * b.y - a.y * b.x;
    let s = px_floordiv(i * b.y - j * b.x, det);
    let t = px_floordiv(j * a.x - i * a.y, det);
    return vec2<i32>(i, j) - s * a - t * b;
}
fn px_lat(p: vec2<f32>, a: vec2<i32>, b: vec2<i32>, k: u32) -> f32 {
    let f = floor(p); let i = i32(f.x); let j = i32(f.y); let u = p.x - f.x; let v = p.y - f.y;
    let c0 = px_corner(i, j, a, b); let c1 = px_corner(i + 1, j, a, b); let c2 = px_corner(i, j + 1, a, b); let c3 = px_corner(i + 1, j + 1, a, b);
    return mix(mix(px_grad(c0.x, c0.y, k, u, v), px_grad(c1.x, c1.y, k, u - 1.0, v), fade_quintic(u)),
               mix(px_grad(c2.x, c2.y, k, u, v - 1.0), px_grad(c3.x, c3.y, k, u - 1.0, v - 1.0), fade_quintic(u)), fade_quintic(v));
}
// features about sx wide and sy tall, on a turned lattice so that no rows and columns show; repeats with the picture in both directions
fn px_noise1(x: f32, y: f32, sx: f32, sy: f32, seed: f32, odd: bool) -> f32 {
    let w = px_units / max(sx, 1e-4); let h = px_tall / max(sy, 1e-4); let key = hash_seed(px_seed, u32(i32(floor(seed))) + 7919u);
    var k = i32(floor(w / 2.236068 + 0.5)); var m = i32(floor(h / 2.236068 + 0.5));
    let turned = k >= 1 && m >= 1; let s = select(1, -1, odd);
    if (!turned) { k = i32(max(floor(w + 0.5), 1.0)); m = i32(max(floor(h + 0.5), 1.0)); }
    let u = x / px_units * f32(k); let v = y / px_tall * f32(m); let t = f32(s);
    let p = select(vec2<f32>(u + 0.37, v + 0.61), vec2<f32>(2.0 * u - t * v + 0.23, t * u + 2.0 * v + 0.71), turned);
    return 1.5 * px_lat(p, select(vec2<i32>(k, 0), vec2<i32>(2 * k, s * k), turned), select(vec2<i32>(0, m), vec2<i32>(-s * m, 2 * m), turned), key);
}
fn px_fade(sx: f32, sy: f32) -> f32 { return clamp(min(sx, sy) / px_texel - 1.0, 0.0, 1.0); }      // finer than the pixels: fades out
fn px_noise(x: f32, y: f32, sx: f32, sy: f32, seed: f32) -> f32 { return px_noise1(x, y, sx, sy, seed, false) * px_fade(sx, sy); }
fn px_fbm(x: f32, y: f32, sx: f32, sy: f32, seed: f32, octaves: f32, gain: f32) -> f32 {
    var a = 1.0; var t = 0.0; var n = 0.0; var bx = sx; var by = sy;
    let many = i32(octaves + px_zero);
    for (var o = 0; o < many; o++) {
        let f = px_fade(bx, by); if (f <= 0.0) { break; }
        t += a * f * px_noise1(x, y, bx, by, seed + f32(o) * 17.0, o % 2 == 1); n += a; a *= gain; bx *= 0.5; by *= 0.5;
    }
    return t / max(n, 1e-6) * 1.4;
}
fn px_smoothstep(x: f32, a: f32, b: f32) -> f32 { let t = clamp((x - a) / select(b - a, 1e-6, abs(b - a) < 1e-6), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }
fn px_pow(a: f32, b: f32) -> f32 { return pow(max(a, 0.0), b); }
fn px_sq(a: f32) -> f32 { return a * a; }
fn px_hypot(a: f32, b: f32) -> f32 { return sqrt(a * a + b * b); }
fn px_asin(a: f32) -> f32 { return asin(clamp(a, -1.0, 1.0)); }
fn px_acos(a: f32) -> f32 { return acos(clamp(a, -1.0, 1.0)); }
fn px_round(a: f32) -> f32 { return floor(a + 0.5); }
// a graphics card may give 14 / 7 = 1.9999999: the rest tells whether the whole number is one off
fn px_div(a: f32, b: f32) -> f32 { let q = floor(a / b); let r = (a - b * q) * sign(b); return q + select(0.0, 1.0, r >= abs(b)) - select(0.0, 1.0, r < 0.0); }
fn px_mod(a: f32, b: f32) -> f32 { return a - b * px_div(a, b); }
fn px_exp(a: f32) -> f32 { return exp(min(a, 80.0)); }
fn px_log(a: f32) -> f32 { return log(max(a, 1e-30)); }
fn px_sqrt(a: f32) -> f32 { return sqrt(max(a, 0.0)); }
fn px_lin(c: vec3<f32>) -> vec3<f32> { return srgb_to_linear(clamp(c / 255.0, vec3<f32>(0.0), vec3<f32>(1.0))); }
fn px_byte(c: vec3<f32>) -> vec3<f32> { let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)); return 255.0 * select(1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055, 12.92 * v, v <= vec3<f32>(0.0031308)); }
"""

READY = '''
@helper
def scoop(x, y, sx, sy, seed, tilt=2, bowl=0.6):
    """broken rock: the lowest of many tilted hollows, about sx by sy big; they meet in sharp ridges. About 0..1; tilt 1..3, bowl 0.4..0.9"""
    n, m = max(round(units / sx), 1), max(round(tall / sy), 1)
    x, y = x / units * n, y / tall * m
    low = 9
    for j in range(-2, 3):
        for i in range(-2, 3):
            cx, cy = floor(x) + i, floor(y) + j
            u, v = cx % n, cy % m
            dx, dy = x - cx - rnd(u, v, seed), y - cy - rnd(u, v, seed + 1)
            r = dx * dx + dy * dy
            far = max(0, r - 1.1)
            low = min(low, 0.9 * rnd(u, v, seed + 2) + (rnd(u, v, seed + 3) - 0.5) * tilt * dx + (rnd(u, v, seed + 4) - 0.5) * tilt * dy + bowl * r + 1.3 * far * far)
    return low

@helper
def cells(x, y, size, seed):
    """irregular cells about size big: the distance to the cell's border (same units) and a random number that belongs to the cell"""
    n, m = max(round(units / size), 1), max(round(tall / size), 1)
    x, y = x / units * n, y / tall * m
    near, bx, by, who = 9, 0, 0, 0
    for j in range(-1, 2):
        for i in range(-1, 2):
            cx, cy = floor(x) + i, floor(y) + j
            u, v = cx % n, cy % m
            dx, dy = cx + rnd(u, v, seed) - x, cy + rnd(u, v, seed + 1) - y
            if hypot(dx, dy) < near:
                near, bx, by, who = hypot(dx, dy), dx, dy, rnd(u, v, seed + 2)
    d = 9
    for j in range(-2, 3):
        for i in range(-2, 3):
            cx, cy = floor(x) + i, floor(y) + j
            u, v = cx % n, cy % m
            dx, dy = cx + rnd(u, v, seed) - x, cy + rnd(u, v, seed + 1) - y
            far = hypot(dx - bx, dy - by)
            if far > 0.0001:
                d = min(d, ((dx + bx) * (dx - bx) + (dy + by) * (dy - by)) / (2 * far))
    return d * size, who

@helper
def box(px, py, w, h, corner=0):
    """distance to the edge of a box around 0, 0 with half width w and half height h: below 0 inside, above 0 outside. corner: how round"""
    qx, qy = abs(px) - w + corner, abs(py) - h + corner
    return min(max(qx, qy), 0) + hypot(max(qx, 0), max(qy, 0)) - corner

@helper
def line(x, y, x0, y0, x1, y1):
    """distance to the line from x0, y0 to x1, y1, and how far along it (0..1)"""
    dx, dy = x1 - x0, y1 - y0
    t = clamp(((x - x0) * dx + (y - y0) * dy) / max(dx * dx + dy * dy, 0.000001), 0, 1)
    return hypot(x - x0 - t * dx, y - y0 - t * dy), t
'''

# name in the recipe -> (WGSL function, number of arguments)
CALLS = {**{f: (f, 1) for f in "floor ceil abs sin cos tan atan sign fract trunc".split()}, "asin": ("px_asin", 1), "acos": ("px_acos", 1), "tanh": ("tanh", 1), "radians": ("radians", 1), "degrees": ("degrees", 1), "step": ("step", 2), "length": ("px_hypot", 2),
         "sqrt": ("px_sqrt", 1), "exp": ("px_exp", 1), "log": ("px_log", 1),
         "round": ("px_round", 1), "int": ("trunc", 1), "float": ("", 1), "bool": ("px_bool", 1), "pow": ("px_pow", 2), "atan2": ("atan2", 2), "hypot": ("px_hypot", 2), "mod": ("px_mod", 2),
         "mix": ("mix", 3), "lerp": ("mix", 3), "clamp": ("clamp", 3), "smoothstep": ("px_smoothstep", 3), "rnd": ("px_rnd", 3)}
SPREAD = {"noise": (["x", "y", "sx", "sy", "seed"], {"seed": "0.0"}), "fbm": (["x", "y", "sx", "sy", "seed", "octaves", "gain"], {"seed": "0.0", "octaves": "5.0", "gain": "0.5"})}
VALUES = {"pi": "3.14159265", "tau": "6.28318531", "texel": "px_texel", "units": "px_units", "tall": "px_tall"}
BIN = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
CMP = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}
PARTS = {"r": 0, "g": 1, "b": 2, "x": 0, "y": 1, "z": 2}
MAX_OUT, MAX_IN, MAX_ROUNDS, MAX_NUMBERS = 8, 12, 4096, 16384
NAME = re.compile(r"[a-z][a-z0-9_]*$")


class Bad(Exception):
    """What cannot be translated: the place, what is wrong and what to write instead."""

    def __init__(self, at: ast.AST, text: str, hint: str | None = None, code: str = "E103"):
        super().__init__(text)
        self.at, self.text, self.hint, self.code = at, text, hint, code


class Broken(Exception):
    """The function uses a name of the recipe that has an error of its own, reported already."""


class Again(Exception):
    """A name got one number above and holds several further down: translate once more, with room for them from the start."""


# What a value consists of: None is one number, a list its parts. (x, y, (r, g, b)) is [None, None, [None, None, None]].

def many(shape) -> int:
    return 1 if shape is None else sum(map(many, shape))


def shape_of(v):
    return [shape_of(q) for q in v] if isinstance(v, (list, tuple)) else None


@dataclass
class Helper:
    fdef: ast.FunctionDef
    args: list[str]
    defaults: dict[str, ast.expr]


@dataclass
class Shader:
    source: str
    inputs: dict[str, str]                      # name of the texture -> field type
    outputs: dict[str, str]
    numbers: list[float] = field(default_factory=list)       # units, 0, then the knobs and (place, rows) of each table in the order they were first used, then the tables
    given: dict[str, Any] = field(default_factory=dict)      # name of the texture -> the value of the recipe


def kind_of(f: ast.FunctionDef) -> str | None:
    """'pixel' or 'helper' for a function with that word above it"""
    for d in f.decorator_list:
        n = d.func if isinstance(d, ast.Call) else d
        if isinstance(n, ast.Name) and n.id in ("pixel", "helper"):
            return n.id
    return None


def helper(f: ast.FunctionDef) -> Helper:
    back = [r.value for r in ast.walk(f) if isinstance(r, ast.Return)]
    if not back or any(v is None for v in back):
        raise Bad(f, f"{f.name} returns nothing", "end it with: return <number>, or several with commas")
    a = f.args
    names = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
    usual = dict(zip([x.arg for x in a.posonlyargs + a.args][::-1], a.defaults[::-1]))
    usual.update({x.arg: d for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None})
    return Helper(f, names, usual)


_ready: dict[str, Helper] = {}


def ready() -> dict[str, Helper]:
    if not _ready:
        _ready.update({f.name: helper(f) for f in ast.parse(READY).body if isinstance(f, ast.FunctionDef)})
    return _ready


HEX = re.compile(r"#[0-9a-fA-F]{6}$")


def colour(v: str) -> list[int]:
    return [int(v[i:i + 2], 16) for i in (1, 3, 5)]


def numbers_of(rows: list) -> tuple:
    """What a list of the recipe is to a function: ("table", rows, shape of a row): numbers, or rows of equally many; ("groups", lists of rows, plain numbers?,
    shape of a row): a list for each piece, of any length; ("other", why not). A colour is three numbers, 0 to 255."""
    ok = lambda x: isinstance(x, (int, float))
    tidy = lambda x: [tidy(q) for q in x] if isinstance(x, (list, tuple)) else colour(x) if isinstance(x, str) and HEX.match(x) else x
    flat = lambda r: [y for x in r for y in (flat(x) if isinstance(x, list) else [x])]
    holds = lambda r: isinstance(r, list) and all(map(ok, flat(r)))
    alike = lambda rs: shape_of(rs[0]) if rs and all(shape_of(r) == shape_of(rs[0]) for r in rs) else [None] * len(flat(rs[0])) if rs else [None]
    rows = tidy(rows)
    if all(map(ok, rows)):
        out, every = ("table", rows, None), rows
    elif not all(map(holds, rows)):
        return ("other", "a list that does not hold numbers only")
    elif len({len(flat(r)) for r in rows}) == 1 and any(ok(x) for r in rows for x in r):
        out, every = ("table", [flat(r) for r in rows], alike(rows)), flat(rows)
    else:                                                                           # one level deeper: a list of rows, or of plain numbers, for each piece
        groups = [[[x] if ok(x) else flat(x) for x in g] for g in rows]
        every, wide = flat(rows), {len(r) for g in groups for r in g}
        if len(wide) > 1:
            return ("other", f"a list whose rows differ in length ({min(wide)} to {max(wide)} numbers)")
        plain = all(ok(x) for g in rows for x in g)
        out = ("groups", groups, plain, None if plain else alike([r for g in rows for r in g]))
    return out if len(every) <= MAX_NUMBERS else ("other", f"a list of {len(every)} numbers (at most {MAX_NUMBERS})")


def flat_names(t: ast.expr) -> list | None:
    """the names of (a, b, (c, d)) in their order, None when something else stands there"""
    if isinstance(t, ast.Name):
        return [t]
    if not isinstance(t, (ast.Tuple, ast.List)):
        return None
    parts = [flat_names(q) for q in t.elts]
    return None if any(p is None for p in parts) else [q for p in parts for q in p]


@dataclass
class Rows:
    """Something a loop goes through: how many, the shape of each, and how to read number i of round c (WGSL)."""

    count: str
    shape: Any
    read: Any
    what: str
    setup: list[str]


def number(v: float) -> str:
    t = f"{float(v):.9g}"
    if t in ("inf", "-inf", "nan"):
        t = "1e30" if t == "inf" else "-1e30" if t == "-inf" else "0.0"
    t = t if any(c in t for c in ".e") else t + ".0"
    return f"({t})" if t.startswith("-") else t


def assigned(f: ast.FunctionDef) -> list[str]:
    return list(dict.fromkeys(n.id for n in ast.walk(f) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)))


class Translate:
    """One @pixel function with everything it uses. ``find(name)``: what the recipe holds under a name: ("number", v), ("table", rows), ("field", type, value),
    ("helper", Helper) or None. ``part(name, attr)``: the output attr of the field node called name, as find gives it."""

    def __init__(self, find, part):
        self.find, self.part = find, part
        self.tables: dict[str, tuple[int, int, bool]] = {}      # name -> its slot in the numbers, columns, a list of lists?
        self.rows: dict[str, int] = {}
        self.slots: list = [0.0, 0.0]                           # what the shader reads first: numbers, and for each table a pair that is known at the end
        self.contents: dict[int, list[float]] = {}              # slot of a table -> its numbers
        self.knobs: dict[str, int] = {}
        self.head: list[str] = []
        self.helpers: dict[str, Helper] = {}
        self.done: list[str] = []                               # helpers written, those they call first
        self.busy: list[str] = []
        self.inputs: dict[str, str] = {}
        self.given: dict[str, Any] = {}
        self.textures: dict[str, str] = {}                      # name in the recipe -> name of the texture
        self.vars: set[str] = set()
        self.fixed: dict[str, tuple] = {}                       # arguments that are numbers, tables or fields
        self.looked: set[str] = set()                           # textures read at other places: a function for each
        self.shapes: dict[str, Any] = {}                        # variables that hold more than one number -> their shape
        self.seen: set[str] = set()                             # variables that have a value already
        self.mixed: set[str] = set()                            # variables that hold 2 numbers after one branch and 3 after the other
        self.room: dict[str, int] = {}                          # arrays to declare: name in the shader -> numbers
        self.widen: dict[tuple, Any] = {}                       # (function, variable) -> the shape it needs from the start
        self.bound: dict[str, tuple] = {}                       # arguments of a helper that are lists or fields: (name in the shader, what find gives)
        self.gives: dict[str, Any] = {}                         # helper as translated -> shape of what it returns
        self.pre: list[str] = []                                # lines that have to stand before the statement being translated
        self.k = self.w = 0
        self.inside = ""

    # ---- names

    def known(self, name: str):
        if self.inside:                                         # a helper sees the recipe, not the arguments of the function that calls it
            return self.bound[name][1] if name in self.bound else self.find(name)
        return self.fixed.get(name) or self.find(name)

    def key(self, name: str) -> str:
        """the name something has in the shader: an argument may be called like something else in the recipe"""
        if self.inside and name in self.bound:
            return self.bound[name][0]
        return f"{name}_arg" if not self.inside and name in self.fixed else name

    def table(self, name: str, rows) -> tuple[int, int, bool]:
        """name: as key() gives it"""
        if name not in self.tables:
            nested = bool(rows) and isinstance(rows[0], (list, tuple))
            flat = [float(v) for r in rows for v in r] if nested else [float(v) for v in rows]
            m, at = len(rows[0]) if nested else 1, len(self.slots)
            self.slots += [0.0, float(len(rows))]
            self.contents[at] = flat
            self.head += [f"fn N_{name}() -> i32 {{ return i32(table[{at + 1}]); }}",
                          f"fn R_{name}(i: i32, j: i32) -> f32 {{ let n = N_{name}(); let a = clamp(select(i, i + n, i < 0), 0, n - 1); let b = clamp(select(j, j + {m}, j < 0), 0, {m - 1}); "
                          f"return table[i32(table[{at}]) + a * {m} + b]; }}"]
            self.tables[name], self.rows[name] = (at, m, nested), len(rows)
        return self.tables[name]

    def numbers(self, units: float) -> list[float]:
        out = [float(units), *self.slots[1:]]
        for at, flat in self.contents.items():
            out[at] = float(len(out))
            out += flat
        return out

    def is_table(self, n: ast.expr):
        if isinstance(n, ast.Name) and n.id not in self.vars:
            got = self.known(n.id)
            if got and got[0] == "table":
                return self.table(self.key(n.id), got[1])
        return None

    def groups(self, n: ast.expr):
        """a list with a list for each piece: (its rows as a table, numbers in a row, holds plain numbers?), or None. In the shader: M_name(piece) rows, the
        first of them and so on at G_name(piece, i)"""
        got = self.known(n.id) if isinstance(n, ast.Name) and n.id not in self.vars else None
        if not got or got[0] != "groups":
            return None
        key, rows = self.key(n.id), [r for g in got[1] for r in g]
        name, first = f"{key}__all", f"{key}__from"
        if name not in self.tables:
            at = [0]
            for g in got[1]:
                at.append(at[-1] + len(g))
            for k, v in ((name, rows or [[0.0]]), (first, at)):
                self.table(k, v)
            self.head += [f"fn O_{key}(g: i32) -> i32 {{ let n = N_{first}() - 1; return clamp(select(g, g + n, g < 0), 0, max(n - 1, 0)); }}",
                          f"fn M_{key}(g: i32) -> i32 {{ let k = O_{key}(g); return select(i32(R_{first}(k + 1, 0)) - i32(R_{first}(k, 0)), 0, N_{first}() < 2); }}",
                          f"fn G_{key}(g: i32, i: i32) -> i32 {{ let n = M_{key}(g); return i32(R_{first}(O_{key}(g), 0)) + clamp(select(i, i + n, i < 0), 0, max(n - 1, 0)); }}"]
        return name, self.tables[name][1], got[2], key

    def chain(self, n: ast.expr) -> tuple[ast.expr, list]:
        at = []
        while isinstance(n, ast.Subscript):
            at.insert(0, n.slice)
            n = n.value
        return n, at

    def source(self, it: ast.expr, k: str) -> Rows | None:
        """what ``for .. in it`` goes through"""
        call = it.func.id if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and not it.keywords else None
        if call == "enumerate" and 1 <= len(it.args) <= 2:
            r = self.source(it.args[0], k)
            first = self.e(it.args[1]) if len(it.args) == 2 else "0.0"
            return r and Rows(r.count, [None, r.shape], lambda c, i: f"(f32({c}) + {first})" if i == 0 else r.read(c, i - 1), r.what, r.setup)
        if call == "zip" and it.args:
            rs = [self.source(a, f"{k}_{i}") for i, a in enumerate(it.args)]
            if any(r is None for r in rs):
                return None
            place = [(r, i) for r in rs for i in range(many(r.shape))]
            least = rs[0].count
            for r in rs[1:]:
                least = f"min({least}, {r.count})"
            return Rows(least, [r.shape for r in rs], lambda c, i: place[i][0].read(c, place[i][1]), "zip()", [x for r in rs for x in r.setup])
        root, at = self.chain(it)
        t = self.is_table(root)
        if t and not at:
            key = self.key(root.id)
            return Rows(f"N_{key}()" if self.rows[key] else "0", self.known(root.id)[2], lambda c, i: f"R_{key}({c}, {i})", root.id, [])
        g = self.groups(root)
        if g and len(at) == 1:
            name, _, _, key = g
            return Rows(f"M_{key}(g{k})", self.known(root.id)[3], lambda c, i: f"R_{name}(G_{key}(g{k}, {c}), {i})", f"{root.id}[..]", [f"let g{k} = i32({self.e(at[0])});"])
        if g and not at:                                               # pairs of points: for (x0, y0), (x1, y1) in segments
            size, part = self.even(root.id)
            name, wide, _, key = g
            return Rows(f"(N_{key}__from() - 1)", part, lambda c, i: f"R_{name}(G_{key}({c}, {i // wide}), {i % wide})", root.id, []) if size else None
        shape = self.shape(it)                                         # a row, a colour, a list written in place: its parts one by one
        if not shape or len({many(q) for q in shape}) != 1:
            return None
        part, texts, what = many(shape[0]), self.texts(it), "the list" if isinstance(it, (ast.Tuple, ast.List)) else ast.unparse(it)
        each = shape[0] if all(q == shape[0] for q in shape) else [None] * part
        if len(shape) <= 64 and all(re.fullmatch(r"\(?[-\w.]+\)?", q) for q in texts) and len(texts) <= 12:

            def read(c, i):
                out = texts[-part + i]
                for a in range(len(shape) - 2, -1, -1):
                    out = f"select({out}, {texts[a * part + i]}, {c} == {a})"
                return out
            return Rows(str(len(shape)), each, read, what, [])
        return Rows(str(len(shape)), each, lambda c, i: f"q{k}[{c} * {part} + {i}]", what, [f"var q{k} = array<f32, {len(texts)}>({', '.join(texts)});"])

    def even(self, name: str) -> tuple[int, Any]:
        """groups that are all equally long, at most 16 rows: how long, and the shape of a whole group; else 0"""
        _, rows, plain, part = self.known(name)
        size = {len(g) for g in rows}
        return (min(size), [part] * min(size)) if len(size) == 1 and 0 < min(size) <= 16 else (0, None)

    def texture(self, name: str, kind: str, value) -> str:
        name = self.key(name)
        if name in self.textures:
            return self.textures[name]
        clean = "in_" + re.sub(r"[^a-z0-9_]", "_", name.lower())
        while clean in self.given:
            clean += "_"
        if len(self.inputs) >= MAX_IN:
            raise Bad(self.fdef, f"{self.fdef.name} reads more than {MAX_IN} fields", "combine some of them before")
        self.inputs[clean], self.given[clean], self.textures[name] = kind, value, clean
        return clean

    def of_field(self, n: ast.AST, name: str, got, attr: str | int | None) -> str:
        """a field of the recipe at this pixel; attr: one of its numbers"""
        if self.inside:
            raise Bad(n, f"'{name}' is a field: a @helper function cannot read it", f"read it at a place, {name}(x, y), or hand it in as a number: {self.inside}(..., {name})")
        kind = got[1]
        t = self.texture(name, kind, got[2])
        if kind in ("Gray", "Id"):
            if attr is not None and attr not in ("r", "x", 0):
                raise Bad(n, f"'{name}' holds one number at every pixel", f"write {name}")
            return f"i_{t}"
        if attr is None or PARTS.get(attr, attr) not in (0, 1, 2)[:2 if kind == "Vec2" else 3]:
            raise Bad(n, f"'{name}' holds {2 if kind == 'Vec2' else 3} numbers at every pixel", f"read one of them: {name}.{'x or ' + name + '.y' if kind == 'Vec2' else 'r, ' + name + '.g, ' + name + '.b (0 to 255)'}")
        return f"i_{t}[{PARTS.get(attr, attr)}]"

    def field_at(self, f: ast.expr):
        """h, w.grime in front of (x, y): the field to look up, as find gives it"""
        if isinstance(f, ast.Name) and f.id not in self.vars:
            got = self.known(f.id)
            return (f.id, got) if got and got[0] == "field" else None
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id not in self.vars:
            got = self.known(f.value.id)
            sub = self.part(f.value.id, f.attr) if got and got[0] == "field" else None
            return (f"{f.value.id}.{f.attr}", sub) if sub else None
        return None

    def look(self, n: ast.Call, name: str, got) -> tuple[str, int]:
        """the field at another place: h(x, y - 3). WGSL and how many numbers it gives"""
        if len(n.args) != 2 or n.keywords:
            raise Bad(n, f"'{name}' is a field: it is read at a place", f"{name}(x, y - 2), or just {name} for this pixel", "E213")
        kind = got[1]
        t = self.texture(name, kind, got[2])
        if t not in self.looked:
            self.looked.add(t)
            size = {"Gray": 1, "Id": 1, "Vec2": 2}.get(kind, 3)
            out, part = ("f32", ".r") if size == 1 else (f"vec{size}<f32>", ".rg" if size == 2 else ".rgb")
            load = lambda q: f"textureLoad({t}, wrap_coord2({q}, vec2<i32>(ctx.size.xy)), 0){part}"
            if kind == "Id":                                                   # ids do not mix
                self.head.append(f"fn S_{t}(x: f32, y: f32) -> f32 {{ return f32({load('vec2<i32>(floor(vec2<f32>(x, y) / px_texel))')}); }}")
            else:
                mixed = "mix(mix(" + load("i") + ", " + load("i + vec2<i32>(1, 0)") + ", w.x), mix(" + load("i + vec2<i32>(0, 1)") + ", " + load("i + vec2<i32>(1, 1)") + ", w.x), w.y)"
                self.head.append(f"fn S_{t}(x: f32, y: f32) -> {out} {{ let p = vec2<f32>(x, y) / px_texel - 0.5; let f = floor(p); let w = p - f; let i = vec2<i32>(f); return "
                                 + (f"px_byte({mixed})" if kind == "Color" else mixed) + "; }")
        return f"S_{t}({self.e(n.args[0])}, {self.e(n.args[1])})", {"Gray": 1, "Id": 1, "Vec2": 2}.get(kind, 3)

    def name(self, n: ast.Name) -> str:
        if n.id in self.vars:
            shape = self.shapes.get(n.id)
            if shape is not None:
                raise Bad(n, f"{n.id} holds {many(shape)} numbers, and one is needed here", f"take one, {n.id}[0]" + (f" (or {n.id}.r, .g, .b)" if many(shape) == 3 else "") + f", or give each a name: {', '.join('abcdefghijklmnop'[:min(many(shape), 16)])} = {n.id}")
            self.seen.add(n.id)
            return f"v_{n.id}"
        got = self.known(n.id)
        if got is None:
            if n.id in VALUES:
                return VALUES[n.id]
            raise Bad(n, f"'{n.id}' is not known in {self.inside_name or self.fdef.name}()", "a function that runs per pixel knows its arguments, its own variables, numbers, lists of numbers and fields of "
                      "the recipe, and texel (size of a pixel), units (width), pi", "E202")
        if got[0] == "number":
            return f"table[{self.knob(n.id, [got[1]])}]"
        if got[0] == "color":
            raise Bad(n, f"'{n.id}' is a colour, three numbers, and one is needed here", f"{n.id}[0] is its red, 0 to 255; or r, g, b = {n.id}")
        if got[0] == "field":
            return self.of_field(n, n.id, got, None)
        if got[0] in ("table", "groups"):
            raise Bad(n, f"'{n.id}' is a list", f"read a row or a number: a, b = {n.id}[i], {n.id}[i][2], len({n.id}), for row in {n.id}")
        if got[0] == "helper":
            raise Bad(n, f"'{n.id}' is a function", f"call it: {n.id}(...)")
        raise Bad(n, f"'{n.id}' is {got[1]}: it cannot be used in a function that runs per pixel", "numbers, colours, lists of them and fields can")

    def knob(self, name: str, v: list) -> int:
        key = self.key(name)
        if key not in self.knobs:
            self.knobs[key] = len(self.slots)
            self.slots += [float(q) for q in v]
        return self.knobs[key]

    @property
    def inside_name(self) -> str:
        return self.inside.split("__")[0]

    # ---- values of several numbers: colours, places, rows

    def hold(self, text: str) -> str:
        """the text itself when it is a name or a number, else a name for its value, so that it is worked out once"""
        if re.fullmatch(r"-?[\w.]+(\[\d+\])?|\(-?[\w.]+\)|i32\(\w+\)", text):
            return text
        self.w += 1
        self.pre.append(f"let w{self.w} = {text};")
        return f"w{self.w}"

    def join(self, n: ast.AST, shapes: list):
        """the shape of a sum, a mix, ..: one number goes with everything"""
        out = None
        for q in shapes:
            if q is None:
                continue
            if out is not None and many(out) != many(q):
                raise Bad(n, f"{many(out)} numbers and {many(q)} numbers do not go together: {ast.unparse(n)}")
            out = q if out is None else out
        return out

    def shape(self, n: ast.expr):
        """what an expression gives: None for one number"""
        parts = {"Vec2": 2, "Vec3": 3, "Color": 3}
        if isinstance(n, (ast.Tuple, ast.List)):
            return [self.shape(q) for q in n.elts]
        if isinstance(n, ast.Constant):
            return [None] * 3 if isinstance(n.value, str) and HEX.match(n.value) else None
        if isinstance(n, ast.Name):
            if n.id in self.mixed:
                raise Bad(n, f"{n.id} holds different things after the two branches above", "use another name in one of them")
            if n.id in self.vars:
                return self.shapes.get(n.id)
            got = self.known(n.id)
            k = 3 if got and got[0] == "color" else parts.get(got[1], 0) if got and got[0] == "field" else 0
            return [None] * k if k else None
        if isinstance(n, ast.BinOp):
            return self.join(n, [self.shape(n.left), self.shape(n.right)])
        if isinstance(n, ast.UnaryOp):
            return None if isinstance(n.op, ast.Not) else self.shape(n.operand)
        if isinstance(n, ast.IfExp):
            return self.join(n, [self.shape(n.body), self.shape(n.orelse)])
        if isinstance(n, ast.Subscript):
            return self.pick(n, True)[0]
        if isinstance(n, ast.Attribute):
            if isinstance(n.value, ast.Name) and n.value.id not in self.vars:
                got = self.known(n.value.id)
                if got and got[0] == "field" and not (n.attr in PARTS and got[1] in parts):
                    sub = self.part(n.value.id, n.attr) if n.value.id not in self.bound else None
                    return [None] * parts[sub[1]] if sub and sub[1] in parts else None
            return None
        if isinstance(n, ast.Call):
            at = self.field_at(n.func)
            if at:
                return [None] * parts[at[1][1]] if at[1][1] in parts else None
            name, args = self.callee(n)
            if name is None:
                return None
            if self.is_helper(name):
                return self.gives[self.use_helper(n, name, args, {k.arg: k.value for k in n.keywords})[0]]
            if name in CALLS and name not in ("rnd", "bool") and not (name == "length" and len(args) == 1) or name in ("min", "max") and len(args) > 1:
                return self.join(n, [self.shape(q) for q in args])
        return None

    def texts(self, n: ast.expr) -> list[str]:
        """an expression as WGSL, one text for each of its numbers"""
        shape = self.shape(n)
        if shape is None:
            return [self.e(n)]
        size = many(shape)
        each = lambda q: self.texts(q) if self.shape(q) is not None else [self.hold(self.e(q))] * size
        if isinstance(n, (ast.Tuple, ast.List)):
            return [t for q in n.elts for t in self.texts(q)]
        if isinstance(n, ast.Constant):
            return [number(v) for v in colour(n.value)]
        if isinstance(n, ast.Name):
            if n.id in self.vars:
                return [f"{self.place(n.id)}[{i}]" for i in range(size)]
            got = self.known(n.id)
            if got[0] == "color":
                at = self.knob(n.id, got[1])
                return [f"table[{at + i}]" for i in range(3)]
            return [self.of_field(n, n.id, got, i) for i in range(size)]
        if isinstance(n, ast.Attribute):
            return [self.of_field(n, f"{n.value.id}.{n.attr}", self.part(n.value.id, n.attr), i) for i in range(size)]
        if isinstance(n, ast.BinOp):
            return [self.binary(n, a, b) for a, b in zip(each(n.left), each(n.right))]
        if isinstance(n, ast.UnaryOp):
            return [f"(-{a})" for a in self.texts(n.operand)] if isinstance(n.op, ast.USub) else self.texts(n.operand)
        if isinstance(n, ast.IfExp):
            c = self.hold(self.cond(n.test))
            return [f"select({b}, {a}, {c})" for a, b in zip(each(n.body), each(n.orelse))]
        if isinstance(n, ast.Subscript):
            return self.pick(n)[1]
        at = self.field_at(n.func)
        if at:
            t = self.hold(self.look(n, *at)[0])
            return [f"{t}[{i}]" for i in range(size)]
        name, args = self.callee(n)
        if self.is_helper(name):
            t = self.hold(self.call_helper(n, name, args, {k.arg: k.value for k in n.keywords}))
            return [f"{t}[{i}]" for i in range(size)]
        return [self.formula(n, name, args, list(p)) for p in zip(*[each(q) for q in self.in_order(n, name, args)])]

    def place(self, name: str) -> str:
        """where a variable of several numbers lies in the shader"""
        size = many(self.shapes[name])
        if size > 256:
            raise Bad(self.fdef, f"{name} holds {size} numbers", "at most 256 in a variable: write long lists at the top of the recipe")
        at = f"v_{name}__{size}"
        self.room[at] = size
        return at

    def pick(self, n: ast.Subscript, only_shape: bool = False) -> tuple[Any, list[str]]:
        """a[i], rows[i][2], rows[i], colour[0]: its shape and its numbers. only_shape: write nothing"""
        root, at = self.chain(n)
        e = (lambda q: "0.0") if only_shape else self.e
        hold = (lambda t: t) if only_shape else self.hold
        t, g, var = self.is_table(root), self.groups(root), isinstance(root, ast.Name) and root.id in self.vars
        if t:
            key, shape = self.key(root.id), self.known(root.id)[2]
            row = hold(f"i32({e(at[0])})")
            read, at = lambda i: f"R_{key}({row}, {i})", at[1:]
        elif g:
            name, wide, plain, key = g
            size, whole = self.even(root.id)
            if len(at) == 1 and size:
                row = hold(f"i32({e(at[0])})")
                return whole, [] if only_shape else [f"R_{name}(G_{key}({row}, {i // wide}), {i % wide})" for i in range(size * wide)]
            if len(at) < 2:
                raise Bad(n, f"{ast.unparse(n)} is a list", f"go through it, for .. in {root.id}[i], or take one number, {root.id}[i][j]{'' if plain else '[0]'}")
            shape, row = self.known(root.id)[3], hold(f"G_{key}(i32({e(at[0])}), i32({e(at[1])}))")
            read, at = lambda i: f"R_{name}({row}, {i})", at[2:]
        elif var and self.shapes.get(root.id) is None:
            raise Bad(n, f"{root.id} is one number", f"write {root.id}")
        else:
            if isinstance(root, ast.Name) and not var:
                got = self.known(root.id)
                if not got or got[0] not in ("field", "color"):
                    self.name(root)                                            # says what is wrong with it: not known, or a list that cannot be used
            shape = self.shape(root)
            if shape is None:
                if isinstance(root, ast.Name):                                 # a field of one number: f[0]
                    return None, [] if only_shape else [self.of_field(n, root.id, self.known(root.id), at[0].value if isinstance(at[0], ast.Constant) else -1)]
                raise Bad(n, f"'{ast.unparse(root)}' is one number", "write it without [ ]")
            if only_shape:
                read = None
            elif var:
                read = lambda i: f"{self.place(root.id)}[{i}]"
            elif all(self.whole(i) is not None for i in at):
                texts = self.texts(root)
                read = lambda i: texts[int(i)]
            else:
                texts = self.texts(root)
                self.w += 1
                self.pre.append(f"var w{self.w} = array<f32, {len(texts)}>({', '.join(texts)});")
                read = lambda i, a=f"w{self.w}": f"{a}[{i}]"
        first, more = 0, ""
        for i in at:
            if shape is None:
                raise Bad(n, f"{ast.unparse(n)}: that is one number already", "take one [ ] away")
            j = self.whole(i)
            if j is not None:
                if not -len(shape) <= j < len(shape):
                    raise Bad(n, f"{ast.unparse(n.value)} holds {len(shape)} {'numbers' if all(q is None for q in shape) else 'parts'}", f"[0] to [{len(shape) - 1}], or a name for each: {', '.join('abcdefghijklmnop'[:min(len(shape), 16)])} = {ast.unparse(n.value)}")
                j %= len(shape)
                first += sum(many(q) for q in shape[:j])
                shape = shape[j]
            else:
                wide = {many(q) for q in shape}
                if len(wide) != 1:
                    raise Bad(n, f"{ast.unparse(n)}: the parts differ in size, so which one has to be a plain number", "[0], [1], ..")
                wide = wide.pop()
                q = hold(f"i32({e(i)})")
                q = f"clamp(select({q}, {q} + {len(shape)}, {q} < 0), 0, {len(shape) - 1})"
                more += f" + {q}" if wide == 1 else f" + {q} * {wide}"
                shape = shape[0]
        return shape, [] if only_shape else [read(f"{first + i}{more}" if more else str(first + i)) for i in range(many(shape))]

    def whole(self, i: ast.expr) -> int | None:
        """the number of a plain [2] or [-1]"""
        v = i.value if isinstance(i, ast.Constant) else -i.operand.value if isinstance(i, ast.UnaryOp) and isinstance(i.op, ast.USub) and isinstance(i.operand, ast.Constant) else None
        return v if isinstance(v, int) else None

    # ---- expressions

    def cond(self, n: ast.expr) -> str:
        if isinstance(n, ast.Compare):
            out, left = [], n.left
            for op, right in zip(n.ops, n.comparators):
                if type(op) not in CMP:
                    raise Bad(n, "this comparison is not known here", "use < <= > >= == !=")
                out.append(f"({self.e(left)} {CMP[type(op)]} {self.e(right)})")
                left = right
            return "(" + " && ".join(out) + ")"
        if isinstance(n, ast.BoolOp):
            return "(" + (" && " if isinstance(n.op, ast.And) else " || ").join(self.cond(v) for v in n.values) + ")"
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            return f"(!{self.cond(n.operand)})"
        return f"({self.e(n)} != 0.0)"

    def e(self, n: ast.expr) -> str:
        if isinstance(n, (ast.Compare, ast.BoolOp)) or isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            return f"select(0.0, 1.0, {self.cond(n)})"
        if isinstance(n, ast.Constant):
            if isinstance(n.value, str) and HEX.match(n.value):
                raise Bad(n, f"{n.value!r} is a colour, three numbers, and one is needed here", 'colours go with colours: mix(col, "#5a4030", 0.3), and come out as (red, green, blue), 0 to 255')
            if not isinstance(n.value, (int, float)):
                raise Bad(n, f"{n.value!r}: a function that runs per pixel works with numbers only", 'write a colour as "#rrggbb" or as three numbers, 0 to 255' if isinstance(n.value, str) and n.value.startswith("#") else None)
            return number(n.value)
        if isinstance(n, ast.Name):
            return self.name(n)
        if isinstance(n, ast.BinOp):
            return self.binary(n, self.e(n.left), self.e(n.right))
        if isinstance(n, ast.UnaryOp):
            return f"(-{self.e(n.operand)})" if isinstance(n.op, ast.USub) else self.e(n.operand)
        if isinstance(n, ast.IfExp):
            return f"select({self.e(n.orelse)}, {self.e(n.body)}, {self.cond(n.test)})"
        if isinstance(n, ast.Subscript):
            return self.entry(n)
        if isinstance(n, ast.Call):
            return self.call(n)
        if isinstance(n, ast.Attribute):
            if isinstance(n.value, ast.Name) and n.value.id == "math" and n.attr in VALUES:
                return VALUES[n.attr]
            return self.attribute(n)
        if isinstance(n, (ast.Tuple, ast.List)):
            raise Bad(n, f"{ast.unparse(n)}: several numbers where one is needed", "take one of them, or work with all: mix(a, b, t) and + - * / go through colours and places number by number")
        raise Bad(n, f"{type(n).__name__} is not known in a function that runs per pixel", "use numbers, if, for, comparisons and calls")

    def binary(self, n: ast.BinOp, a: str, b: str) -> str:
        if isinstance(n.op, ast.Pow):
            return f"px_sq({a})" if isinstance(n.right, ast.Constant) and n.right.value == 2 else f"px_pow({a}, {b})"
        if isinstance(n.op, ast.Mod):
            return f"px_mod({a}, {b})"
        if isinstance(n.op, ast.FloorDiv):
            return f"px_div({a}, {b})"
        if type(n.op) not in BIN:
            raise Bad(n, "this operator is not known here", "use + - * / // % **")
        return f"({a} {BIN[type(n.op)]} {b})"

    def attribute(self, n: ast.Attribute) -> str:
        v = n.value
        if n.attr in PARTS and not (isinstance(v, ast.Name) and v.id not in self.vars) and not isinstance(v, ast.Attribute) and self.shape(v) is not None:       # col.r, p.y
            if PARTS[n.attr] >= many(self.shape(v)):
                raise Bad(n, f"{ast.unparse(v)} holds {many(self.shape(v))} numbers", f"{ast.unparse(v)}[0]")
            return self.texts(v)[PARTS[n.attr]]
        if isinstance(v, ast.Name) and v.id not in self.vars:
            got = self.known(v.id)
            if got and got[0] == "field" and n.attr in PARTS and got[1] in ("Color", "Vec2", "Vec3"):
                return self.of_field(n, v.id, got, n.attr)
            sub = self.part(v.id, n.attr) if got and got[0] == "field" else None
            if sub:
                return self.of_field(n, f"{v.id}.{n.attr}", sub, None)
        if isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name) and v.value.id not in self.vars:        # s.uv.x
            sub = self.part(v.value.id, v.attr)
            if sub:
                return self.of_field(n, f"{v.value.id}.{v.attr}", sub, n.attr)
        if isinstance(v, ast.Call):
            raise Bad(n, f"{ast.unparse(v.func)}() cannot be called in a function that runs per pixel", f"ready-made nodes are called outside it: a = {ast.unparse(v)}, then use a.{n.attr} inside", "E201")
        raise Bad(n, f"'{ast.unparse(n)}' is not known here", "outputs of a node of the recipe can be read as name.output, colours as name.r")

    def entry(self, n: ast.Subscript) -> str:
        shape, texts = self.pick(n)
        if shape is not None:
            raise Bad(n, f"{ast.unparse(n)} is a row of {len(texts)} numbers, and one is needed here", f"take one, {ast.unparse(n)}[0], or all: {', '.join('abcdefghijklmnop'[:min(len(texts), 16)])} = {ast.unparse(n)}")
        return texts[0]

    def callee(self, n: ast.Call) -> tuple[str | None, list]:
        """the name of a function and what it gets: x.clamp(0, 1) is clamp(x, 0, 1), math.sqrt is sqrt"""
        f, args = n.func, list(n.args)
        if isinstance(f, ast.Name):
            return f.id, list(args[0].elts) if f.id in ("min", "max") and len(args) == 1 and isinstance(args[0], (ast.Tuple, ast.List)) else args
        if not isinstance(f, ast.Attribute):
            return None, args
        if isinstance(f.value, ast.Name) and f.value.id in ("math", "np", "numpy"):
            return {"arctan2": "atan2", "arctan": "atan", "power": "pow", "minimum": "min", "maximum": "max", "fmod": "mod", "fabs": "abs", "clip": "clamp"}.get(f.attr, f.attr), args
        return (f.attr, [f.value, *args]) if f.attr in CALLS or f.attr in ("min", "max") else (None, args)

    def is_helper(self, name: str | None) -> bool:
        own = self.find(name) if name else None
        return bool(own and own[0] == "helper" or name in ready() and name not in CALLS)

    def in_order(self, n: ast.Call, name: str, args: list) -> list:
        """what a plain function gets, checked"""
        if name in ("min", "max"):
            if len(args) < 2 or n.keywords:
                raise Bad(n, f"{name}() needs two or more numbers", None, "E213")
            return args
        _, count = CALLS[name]
        if n.keywords or len(args) != count:
            raise Bad(n, f"{name}() takes {count} number{'s' if count > 1 else ''}", {"smoothstep": "smoothstep(x, from, to)", "clamp": "clamp(x, lowest, highest)", "mix": "mix(a, b, share of b)",
                                                                                      "rnd": "rnd(i, j, seed): a random number 0..1 for whole numbers i, j"}.get(name), "E213")
        if name == "smoothstep" and isinstance(args[0], ast.Constant) and isinstance(args[1], ast.Constant) and not isinstance(args[2], ast.Constant):
            return [args[2], *args[:2]]                                        # smoothstep(lo, hi, x), the order of the shader languages
        return args

    def formula(self, n: ast.Call, name: str, args: list, given: list[str]) -> str:
        if name in ("min", "max"):
            out = given[0]
            for x in given[1:]:
                out = f"{name}({out}, {x})"
            return out
        return f"{CALLS[name][0]}({', '.join(given)})"

    def call(self, n: ast.Call) -> str:
        f = n.func
        at = self.field_at(f)
        if at:
            text, size = self.look(n, *at)
            if size > 1:
                raise Bad(n, f"{ast.unparse(n)} gives {size} numbers, and one is needed here", f"take one: {ast.unparse(n)}[0]")
            return text
        name, args = self.callee(n)
        if name is None:
            if isinstance(f, ast.Attribute):
                raise Bad(n, f"{ast.unparse(f)}() is not known in a function that runs per pixel", "ready-made nodes are called outside it; their results can be used inside")
            raise Bad(n, "only plain calls like noise(x, y, 4, 4, 1) are possible here")
        kw = {k.arg: k.value for k in n.keywords}
        if self.is_helper(name):
            text = self.call_helper(n, name, args, kw)
            size = many(self.gives[self.use_helper(n, name, args, kw)[0]])
            if size > 1:
                names = {"cells": "d, who", "line": "d, t"}.get(name, ", ".join("abcdefghijklmnop"[:min(size, 16)]))
                raise Bad(n, f"{name}() gives {size} numbers, and one is needed here", f"write {names} = {ast.unparse(n)}, or take one: {ast.unparse(n)}[0]")
            return text
        if name == "len":
            if len(args) == 1 and self.is_table(args[0]):
                return f"f32(N_{self.key(args[0].id)}())"
            g = self.groups(self.chain(args[0])[0]) if len(args) == 1 else None
            at = self.chain(args[0])[1] if g else []
            if g and len(at) < 2:
                return f"f32(M_{g[3]}(i32({self.e(at[0])})))" if at else f"f32(N_{g[3]}__from() - 1)"
            shape = self.shape(args[0]) if len(args) == 1 else None
            if shape is None:
                raise Bad(n, "len() takes a list of the recipe")
            return number(len(shape))
        if name in SPREAD:
            order, usual = SPREAD[name]
            got = {**dict(zip(order, args)), **kw}
            wrong = [k for k in got if k not in order]
            miss = [k for k in order if k not in got and k not in usual]
            if len(args) > len(order) or wrong or miss:
                raise Bad(n, f"{name}(): " + (f"missing {', '.join(miss)}" if miss else f"not known: {', '.join(map(str, wrong))}" if wrong else "too many numbers"),
                          f"{name}(x, y, sx, sy, seed{', octaves=5, gain=0.5' if name == 'fbm' else ''}): sx and sy are the width and height of the features, in units", "E213")
            return f"px_{name}(" + ", ".join(self.e(got[k]) if k in got else usual[k] for k in order) + ")"
        if name in ("min", "max", "length", "sum") and len(args) == 1 and not kw and self.shape(args[0]) is not None:      # of all its numbers
            t = [self.hold(q) for q in self.texts(args[0])]
            if name == "length":
                return "sqrt(" + " + ".join(f"{q} * {q}" for q in t) + ")"
            if name == "sum":
                return f"({' + '.join(t)})"
            return self.formula(n, name, args, t)
        if name not in CALLS and name not in ("min", "max"):
            raise Bad(n, f"{name}() is not known in a function that runs per pixel", f"known: noise fbm min max sum len {' '.join(CALLS)} {' '.join(h for h in ready() if h not in CALLS)}. Ready-made nodes are called outside; "
                      "their results can be used inside", "E201")
        args = self.in_order(n, name, args)
        if name == "bool":
            return f"select(0.0, 1.0, {self.cond(args[0])})"
        return self.formula(n, name, args, [self.e(q) for q in args])

    def handed(self, h: Helper, a: str, v: ast.expr):
        """what an argument of a helper is: ("list or field", its name in the shader, what find gives), or its shape"""
        if isinstance(v, ast.Name) and v.id not in self.vars:
            got = self.known(v.id)
            if got and got[0] in ("table", "groups"):
                return (self.key(v.id), got)
        at = self.field_at(v) if isinstance(v, (ast.Name, ast.Attribute)) else None
        if at and any(isinstance(q, ast.Call) and isinstance(q.func, ast.Name) and q.func.id == a for q in ast.walk(h.fdef)):      # the helper reads it at places
            self.texture(at[0], at[1][1], at[1][2])
            return (self.key(at[0]), at[1])
        return self.shape(v)

    def arguments(self, n: ast.Call, name: str, args, kw) -> tuple[Helper, dict[str, ast.expr]]:
        own = self.find(name)
        h = own[1] if own and own[0] == "helper" else ready()[name]
        wrong = [k for k in kw if k not in h.args]
        got = {**dict(zip(h.args, args)), **kw}
        miss = [a for a in h.args if a not in got and a not in h.defaults]
        if len(args) > len(h.args) or wrong or miss:
            raise Bad(n, f"{name}(): " + (f"missing {', '.join(miss)}" if miss else f"not known: {', '.join(map(str, wrong))}" if wrong else "too many numbers"),
                      f"{name}({', '.join(a + ('=' + ast.unparse(h.defaults[a]) if a in h.defaults else '') for a in h.args)})", "E213")
        return h, {a: got.get(a, h.defaults.get(a)) for a in h.args}

    def call_helper(self, n: ast.Call, name: str, args, kw) -> str:
        h, got = self.arguments(n, name, args, kw)
        made, kinds = self.use_helper(n, name, args, kw)
        out = []
        for a in h.args:
            if kinds[a] is None:
                out.append(self.e(got[a]))
            elif not isinstance(kinds[a], tuple):
                out.append(f"array<f32, {many(kinds[a])}>({', '.join(self.texts(got[a]))})")
        return f"p_{made}({', '.join(out)})"

    def use_helper(self, n: ast.AST, name: str, args, kw) -> tuple[str, dict]:
        """its name in the shader and what its arguments are. A helper is written once for every kind of arguments: numbers, colours, this or that list"""
        h, got = self.arguments(n, name, args, kw)
        kinds = {a: self.handed(h, a, v) for a, v in got.items()}
        special = {a: (k[0] if isinstance(k, tuple) else k) for a, k in kinds.items() if k is not None}
        made = name if not special else f"{name}__{hashlib.sha256(repr(sorted(special.items())).encode()).hexdigest()[:6]}"
        if made in self.helpers:
            return made, kinds
        if name in self.busy:
            raise Bad(n, f"{name}() calls itself", "write it with a loop")
        self.busy.append(name)
        keep = self.vars, self.inside, self.shapes, self.seen, self.room, self.bound, self.pre, self.fdef, self.mixed
        body = self.function(h, made, kinds)
        self.vars, self.inside, self.shapes, self.seen, self.room, self.bound, self.pre, self.fdef, self.mixed = keep
        self.busy.pop()
        self.helpers[made] = h
        self.done += body
        return made, kinds

    def function(self, h: Helper, name: str, kinds: dict) -> list[str]:
        mine = assigned(h.fdef)
        lists = {a: k for a, k in kinds.items() if isinstance(k, tuple)}
        plain = [a for a in h.args if a not in lists]
        for a in lists:
            if a in mine:
                raise Bad(h.fdef, f"{a} is a list or a field here and gets a new value in {h.fdef.name}()", "use another name for the new value")
        self.vars, self.inside, self.bound, self.fdef = {*plain, *mine}, name, lists, h.fdef
        self.shapes, self.seen, self.room, self.pre = {a: kinds[a] for a in plain if kinds[a] is not None}, set(plain), {}, []
        self.mixed = set()
        first: list = []

        def back(s):
            shape, t = self.shape(s.value), self.texts(s.value)
            if not first:
                first.append(shape)
            if len(t) != many(first[0]) or len(t) > 256:
                raise Bad(s, f"{h.fdef.name}: every return gives the same number of values, here {len(t)}, above {many(first[0])}", "return a, b in every place")
            return [f"return {t[0]};"] if len(t) == 1 else [f"return {typed(len(t))}({', '.join(t)});"]

        typed = lambda k: "f32" if k == 1 else f"vec{k}<f32>" if k <= 4 else f"array<f32, {k}>"
        body = self.body(h.fdef.body, "    ", back)
        kind = typed(many(first[0]))
        self.gives[name] = first[0] if many(first[0]) > 1 else None
        out = [f"fn p_{name}(" + ", ".join(f"a_{a}: " + ("f32" if kinds[a] is None else f"array<f32, {many(kinds[a])}>") for a in plain) + f") -> {kind} {{"]
        out += [f"    var v_{a} = a_{a};" if kinds[a] is None else f"    var v_{a}__{many(kinds[a])} = a_{a};" for a in plain]
        have = {f"v_{a}__{many(kinds[a])}" for a in plain if kinds[a] is not None}
        out += [f"    var v_{a} = 0.0;" for a in mine if a not in h.args or kinds[a] is not None]
        out += [f"    var {r}: array<f32, {k}>;" for r, k in self.room.items() if r not in have]
        return out + body + ([] if isinstance(h.fdef.body[-1], ast.Return) else [f"    return {kind}({'0.0' if many(first[0]) <= 4 else ''});"]) + ["}"]

    # ---- statements

    def store(self, t: ast.Name, shape, texts: list[str], fresh: bool) -> list[str]:
        """a name gets a value. fresh: the name of a loop, which may hold something else than before"""
        name, key = t.id, (self.inside, t.id)
        old, room = self.shapes.get(name), self.widen.get(key)
        if not fresh:
            if shape is None and (old is not None or room is not None):           # col = 0: all its numbers
                shape = old if old is not None else room
                texts = texts * many(shape)
            elif shape is not None and old is None and name in self.seen and room is None:
                self.widen[key] = shape
                raise Again
            elif shape is not None and old is not None and many(old) != many(shape):
                raise Bad(t, f"{name} holds {many(old)} numbers above and would get {many(shape)} here", "use another name")
        self.seen.add(name)
        self.mixed.discard(name)
        if shape is None:
            self.shapes.pop(name, None)
            return [f"v_{name} = {texts[0]};"]
        self.shapes[name] = shape
        at = self.place(name)
        return [f"{at}[{i}] = {q};" for i, q in enumerate(texts)]

    def bind(self, t: ast.expr, shape, texts: list[str], fresh: bool, what: str) -> list[str]:
        """names = values, as Python deals them out"""
        if isinstance(t, ast.Name):
            return self.store(t, shape, texts, fresh)
        if not isinstance(t, (ast.Tuple, ast.List)):
            raise Bad(t, "only plain names can stand on the left side here" if not fresh else "only plain names can stand between for and in")
        if shape is not None and len(shape) == len(t.elts):
            out, at = [], 0
            for q, part in zip(t.elts, shape):
                out += self.bind(q, part, texts[at:at + many(part)], fresh, what)
                at += many(part)
            return out
        names, size = flat_names(t), many(shape)
        if names is None:
            raise Bad(t, "only plain names can stand on the left side here")
        if len(names) == size:                                                     # x, y, r, g, b for (x, y, (r, g, b))
            return [q for i, name in enumerate(names) for q in self.store(name, None, [texts[i]], fresh)]
        numbers = f"{size} number{'s' if size > 1 else ''}"
        if fresh:
            raise Bad(t, f"{what} has {numbers} in a row, {len(names)} name{'s' if len(names) != 1 else ''} stand here")
        raise Bad(t, f"{len(names)} names on the left, {numbers} on the right")

    def assign(self, t: ast.expr, v: ast.expr, k: int) -> list[str]:
        if isinstance(t, ast.Subscript) and isinstance(self.chain(t)[0], ast.Name) and self.chain(t)[0].id in self.vars:       # col[1] = 40
            shape, at = self.pick(t)
            new = self.texts(v)
            if len(new) not in (1, len(at)):
                raise Bad(t, f"{ast.unparse(t)} is {len(at)} numbers and would get {len(new)}")
            new = new if len(new) == len(at) else [self.hold(new[0])] * len(at)
            return [f"let t{k}_{i} = {q};" for i, q in enumerate(new)] + [f"{q} = t{k}_{i};" for i, q in enumerate(at)]
        shape, texts = self.shape(v), None
        if shape is None:
            if not isinstance(t, ast.Name):
                self.bind(t, None, ["0.0"], False, "")                             # says what is wrong
            return self.store(t, None, [self.e(v)] if t.id not in self.shapes and (self.inside, t.id) not in self.widen else [self.hold(self.e(v))], False)
        texts = self.texts(v)
        lines = self.bind(t, shape, [f"t{k}_{i}" for i in range(len(texts))], False, "")
        return [f"let t{k}_{i} = {q};" for i, q in enumerate(texts)] + lines

    def loop(self, s: ast.For, k: int, ret) -> list[str]:
        it, t = s.iter, s.target
        call = it.func.id if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) else None
        if call == "range" and 1 <= len(it.args) <= 3 and isinstance(t, ast.Name):
            a = [self.e(x) for x in it.args]
            lo, hi, step = (a[0], a[1], a[2]) if len(a) == 3 else (a[0], a[1], "1.0") if len(a) == 2 else ("0.0", a[0], "1.0")
            down = len(a) == 3 and step.startswith("(-")
            first = self.store(t, None, [f"c{k}"], True)
            return [f"let n{k} = {hi};", f"var r{k} = 0;", f"for (var c{k} = {lo}; c{k} {'>' if down else '<'} n{k}; c{k} += {step}) {{", f"    r{k} += 1; if (r{k} > {MAX_ROUNDS}) {{ break; }}",
                    *["    " + q for q in first], *self.body(s.body, "    ", ret), "}"]
        r = self.source(it, str(k))
        if not r:
            root = self.chain(it.args[0] if isinstance(it, ast.Call) and it.args else it)[0]
            if isinstance(root, ast.Name) and root.id not in self.vars:
                self.name(root)                                                          # says what is wrong with the list
            raise Bad(s, "this loop is not known in a function that runs per pixel", "write: for i in range(n), for a, b in rows, for i, (a, b) in enumerate(rows), for a, b in rows[i], for t in (1, 2, 5)")
        if r.count == "0":                                                               # an empty list: nothing happens
            return []
        c = f"c{k}"
        lines = self.bind(t, r.shape, [r.read(c, i) for i in range(many(r.shape))], True, r.what)
        inner = self.body(s.body, "    ", ret)
        return [*r.setup, f"let n{k} = {r.count};", f"for (var {c} = 0; {c} < n{k}; {c}++) {{", *["    " + q for q in lines], *inner, "}"]

    def body(self, stmts, pad: str, ret) -> list[str]:
        out: list[str] = []
        keep = self.pre
        for s in stmts:
            self.k += 1
            self.pre = []
            lines, ends = self.statement(s, self.k, ret)
            out += self.pre + lines
            if ends:                                                           # what follows is never reached, and WGSL refuses it
                break
        self.pre = keep
        return [pad + x for x in out]

    def statement(self, s: ast.stmt, k: int, ret) -> tuple[list[str], bool]:
        if isinstance(s, ast.Pass) or isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
            return [], False
        if isinstance(s, ast.Assign):
            out = []
            for t in s.targets[::-1]:
                out += self.assign(t, s.value if t is s.targets[-1] else s.targets[-1], k) if len(s.targets) == 1 else ["{", *self.assign(t, s.value if t is s.targets[-1] else s.targets[-1], k), "}"]
            return out, False
        if isinstance(s, ast.AnnAssign) and s.value is not None:
            return self.assign(s.target, s.value, k), False
        if isinstance(s, ast.AugAssign):
            if not isinstance(s.target, (ast.Name, ast.Subscript)):
                raise Bad(s, "only plain names can stand on the left side here")
            left = ast.copy_location(ast.parse(ast.unparse(s.target), mode="eval").body, s)
            for q in ast.walk(left):
                ast.copy_location(q, s)
            return self.assign(s.target, ast.copy_location(ast.BinOp(left, s.op, s.value), s), k), False
        if isinstance(s, ast.If):
            test = self.cond(s.test)
            pre, before = self.pre, dict(self.shapes)
            out = [f"if ({test}) {{", *self.body(s.body, "    ", ret), "}"]
            if s.orelse:
                out[-1] = "} else {"
                after = self.shapes
                self.shapes = dict(before)
                out += [*self.body(s.orelse, "    ", ret), "}"]
                for name in {*after, *self.shapes}:                            # one branch makes it a colour, the other a number
                    a, b = after.get(name), self.shapes.get(name)
                    if (a is None) != (b is None) and name in self.seen and (self.inside, name) not in self.widen:
                        self.widen[(self.inside, name)] = a if a is not None else b
                        raise Again
                    self.shapes[name] = a if a is not None else b
                    if a is not None and b is not None and many(a) != many(b):
                        self.mixed.add(name)
            self.pre = pre
            return out, False
        if isinstance(s, ast.For) and not s.orelse:
            pre = self.pre
            out = self.loop(s, k, ret)
            self.pre = pre
            return out, False
        if isinstance(s, ast.While) and not s.orelse:
            test = self.cond(s.test)
            pre, self.pre = self.pre, []                                       # worked out anew in every round
            return [f"for (var c{k} = 0; c{k} < {MAX_ROUNDS}; c{k}++) {{", *["    " + q for q in pre], f"    if (!{test}) {{ break; }}", *self.body(s.body, "    ", ret), "}"], False
        if isinstance(s, ast.Continue):
            return ["continue;"], False
        if isinstance(s, ast.Break):
            return ["break;"], False
        if isinstance(s, ast.Return):
            return ret(s), True
        raise Bad(s, f"{type(s).__name__} is not known in a function that runs per pixel", "there are =, +=, if, for, while, continue, break, return")

    # ---- the whole

    def pixel(self, f: ast.FunctionDef, units: float, out: list[str] | None, fixed: dict[str, tuple]) -> Shader:
        for _ in range(200):
            try:
                return self.once(f, units, out, fixed)
            except Again:
                widen = self.widen
                self.__init__(self.find, self.part)
                self.widen = widen
        raise Bad(f, f"{f.name} cannot be translated: its variables change between one number and several", "use different names for them")

    def once(self, f: ast.FunctionDef, units: float, out: list[str] | None, fixed: dict[str, tuple]) -> Shader:
        self.fdef, self.fixed = f, fixed
        back = [r.value for r in ast.walk(f) if isinstance(r, ast.Return)]
        if not back or any(v is None for v in back):
            raise Bad(f, f"{f.name} returns nothing", "end it with: return <value>, ...")
        names = out or outputs_of(back)
        for q in names:
            if not NAME.match(q):
                raise Bad(f, f"'{q}' cannot be the name of an output", 'small letters, digits and _: @pixel(out="height id tone")')
        if len(names) > MAX_OUT or len(set(names)) != len(names):
            raise Bad(f, f"{f.name} has {len(names)} outputs", f"at most {MAX_OUT}, each with its own name")
        kinds = {q: "Id" if q == "id" or q.endswith("_id") else "Color" if q in ("color", "colour", "albedo") or q.endswith(("_color", "_colour")) else "Vec2" if q == "uv" else self.widen.get(("", f"-> {q}"), "Gray") for q in names}
        mine = assigned(f)
        self.vars = {"x", "y", *mine}
        args = [a.arg for a in f.args.posonlyargs + f.args.args]
        ax, ay = args[:2]
        self.vars |= {ax, ay}
        self.seen = {ax, ay}

        def ret(s):
            v = s.value
            if isinstance(v, ast.Dict):
                got = dict(zip([getattr(k, "value", None) for k in v.keys], v.values))
                values = [(self.shape(got[q]), self.texts(got[q])) for q in names if q in got]
            else:
                shape, t = self.shape(v), self.texts(v)
                if len(names) == 1:
                    values = [(shape, t)]
                elif shape is not None and len(shape) == len(names):
                    ends = [sum(map(many, shape[:i])) for i in range(len(shape) + 1)]
                    values = [(q, t[a:b]) for q, a, b in zip(shape, ends, ends[1:])]
                else:
                    values = [(None, [q]) for q in t]
            if len(values) != len(names):
                raise Bad(s, f"{f.name} gives {len(values)} values here, but has {len(names)} outputs: {' '.join(names)}", "every return gives all of them")
            o = []
            for q, (shape, t) in zip(names, values):
                k, size = kinds[q], len(t)
                if k == "Gray" and size == 3 and q not in ("height", "h", "edge", "mask", "tone", "rough", "roughness", "metallic", "metal"):      # three numbers are a colour
                    self.widen[("", f"-> {q}")] = "Color"
                    raise Again
                want = {"Color": 3, "Vec2": 2}.get(k, 1)
                if size == 1 and want > 1 and ("", f"-> {q}") in self.widen or k == "Color" and size == 1:
                    t = [self.hold(t[0])] * want
                elif size != want:
                    raise Bad(s, f"{q} is given as {'(red, green, blue), 0 to 255' if want == 3 else '(across, down)' if want == 2 else 'one number'}, here it gets {size}", f"return ..., ({', '.join('rgb' if want == 3 else 'uv')})" if want > 1 else
                              "cells() and line() give two numbers: d, who = cells(..)" if size == 2 else "a colour is returned under a name like color or paint_color")
                p = ", ".join(t)
                if k == "Color" or k == "Vec2":
                    o.append(f"textureStore(out_{q}, at, vec4<f32>(" + (f"px_lin(vec3<f32>({p})), 1.0));" if want == 3 else f"{p}, 0.0, 1.0));"))
                elif k == "Id":
                    o.append(f"textureStore(out_{q}, at, vec4<u32>(u32(max({p}, 0.0)), 0u, 0u, 0u));")
                else:
                    o.append(f"textureStore(out_{q}, at, gray4({p}));")
            return o + ["return;"]

        main = self.body(f.body, "    ", ret)
        read = [f"    let i_{t} = " + {"Gray": f"textureLoad({t}, at, 0).r;", "Id": f"f32(textureLoad({t}, at, 0).r);", "Vec2": f"textureLoad({t}, at, 0).rg;"}.get(
            k, f"px_byte(textureLoad({t}, at, 0).rgb);" if k == "Color" else f"textureLoad({t}, at, 0).rgb;") for t, k in self.inputs.items()]
        src = [LIB, *self.head, *self.done, "@compute @workgroup_size(8, 8)", "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {",
               "    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }", "    let at = vec2<i32>(gid.xy);",
               "    px_units = table[0]; px_zero = table[1]; px_texel = px_units / f32(ctx.size.x); px_tall = px_texel * f32(ctx.size.y); px_seed = hash_seed(ctx.seed, params.seed);",
               f"    var v_{ax} = (f32(gid.x) + 0.5) * px_texel;", f"    var v_{ay} = (f32(gid.y) + 0.5) * px_texel;", *read,
               *[f"    var v_{q} = 0.0;" for q in mine if q not in (ax, ay)], *[f"    var {r}: array<f32, {k}>;" for r, k in self.room.items()], *main, "}"]
        return Shader("\n".join(src) + "\n", dict(self.inputs), kinds, self.numbers(units), dict(self.given))


def outputs_of(back: list[ast.expr]) -> list[str]:
    """the outputs' names when none are written above the function: the keys, or the names that are returned"""
    v = back[-1]
    if isinstance(v, ast.Dict) and all(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in v.keys):
        return [k.value for k in v.keys]
    els = v.elts if isinstance(v, ast.Tuple) else [v]
    if len(els) == 1:
        return [els[0].id.lower() if isinstance(els[0], ast.Name) else "height"]
    if all(isinstance(q, ast.Name) for q in els):
        return [q.id.lower() for q in els]
    raise Bad(v, f"{len(els)} values are returned, but they have no names", 'name them above the function, in this order: @pixel(units=128, out="height id edge")')


# ---------------------------------------------------------------------------- the node

def node_name(fname: str, source: str) -> str:
    return f"own_{re.sub(r'[^a-z0-9_]', '_', fname.lower())}_{hashlib.sha256(source.encode()).hexdigest()[:12]}"


def declare(registry, name: str, spec: dict):
    """The node of a shader that came with a recipe or an IR. The registry keeps such nodes apart from its own."""
    from patina.core import registry as R

    have = registry.own.get(name)
    if have is not None:
        return have
    if name != node_name(name[4:-13], spec["wgsl"]):
        raise ValueError(f"{name}: the shader is not the one the name stands for")
    kinds = {"Gray": R.Gray, "Id": R.Id, "Color": R.Color, "Vec2": R.Vec2, "Vec3": R.Vec3}
    decl = R.make_decl(name, category="pattern", inputs={k: kinds[v] for k, v in spec["inputs"].items()}, outputs={k: kinds[v] for k, v in spec["outputs"].items()},
                       params={"numbers": R.Numbers(), "seed": R.Seed()}, wgsl="own.wgsl", table=lambda ctx, p: p["numbers"], table_type="f32", doc="a @pixel function of the recipe", module="recipe")
    decl.kernel().source_override = spec["wgsl"]
    registry.own[name] = decl
    return decl
