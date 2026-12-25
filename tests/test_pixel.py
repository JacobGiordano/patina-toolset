"""@pixel functions of a recipe (patina/lang/pixel.py): ordinary Python with numbers, worked out for every pixel in one shader."""

import json

import numpy as np
import pytest

from patina.core.evaluator import evaluate
from patina.lang import compile_recipe

TAIL = "\nmaterial(base=surface(albedo=\"#808080\", roughness=0.8, height=fbm(freq=4)))\n"


def run(text, *names, n=64):
    r = compile_recipe(text, "t.pat")
    assert r.ok, r.diagnostics
    f = evaluate(r.ir, size=(n, n), outputs=list(names)).fields
    return f[names[0]] if len(names) == 1 else [f[k] for k in names]


def problem(text):
    r = compile_recipe(text + TAIL, "t.pat")
    assert not r.ok
    d = [d for d in r.diagnostics if d.is_error][0]
    return f"{d.code} {d.message} | {d.hint or ''}", d.span


def place(n=64, units=1.0):
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n * units
    return x, y


def test_tables_loops_and_conditions():
    text = """
rows = [(0, 20, 31, 64), (31, 20, 66, 64), (70, 5, 120, 100)]
@pixel(units=128, out="height id edge")
def slabs(x, y):
    edge, me = -9, 0
    for i in range(len(rows)):
        x0, y0, x1, y1 = rows[i]
        side = min(min(x - x0, x1 - x), min(y - y0, y1 - y))
        if side > edge:
            edge, me = side, i + 1
    if edge < 0:
        return -1, 0, edge
    return 0.1 * me, me, edge
@pixel(units=128, out="edge")
def again(x, y):
    edge = -9
    for i, (x0, y0, x1, y1) in enumerate(rows):
        edge = max(edge, min(x - x0, x1 - x, y - y0, y1 - y) + 0 * i)
    return edge
s = slabs()
t = again()
"""
    h, i, e, t = run(text + "a = s.height\nb = s.id\nc = s.edge\n", "a", "b", "c", "t")
    x, y = place(units=128)
    want = np.full(x.shape, -9.0)
    who = np.zeros(x.shape, int)
    for k, (x0, y0, x1, y1) in enumerate([(0, 20, 31, 64), (31, 20, 66, 64), (70, 5, 120, 100)]):
        side = np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y))
        who, want = np.where(side > want, k + 1, who), np.maximum(want, side)
    assert np.abs(e - want).max() < 1e-4 and np.abs(t - want).max() < 1e-4
    assert np.array_equal(i, np.where(want < 0, 0, who))
    assert np.abs(h - np.where(want < 0, -1, 0.1 * who)).max() < 1e-5


def test_values_of_the_recipe_are_known_inside():
    text = """
k = 3
levels = [0.1, 0.5, 0.9]
wide = [v * 2 for v in levels]
f = fbm(freq=4)
t = tiles(count=(4, 4))
colour = f * "#ff8040"
def twice(a, b=2):
    return a * b
@pixel
def g(x, y, m, gain=0.5):
    total = 0
    for v in wide:
        total += v
    return total + k * levels[1] + f + gain * m + twice(t.uv.x) + colour.r / 255 + levels[-1]
out = g(f)
"""
    out, f, uv, c = run(text + "uv = t.uv\n", "out", "f", "uv", "colour")
    c = c[..., 0]
    red = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)
    assert np.abs(out - (3.0 + 1.5 + f + 0.5 * f + 2 * uv[..., 0] + red + 0.9)).max() < 2e-3


def test_ways_to_write_the_outputs():
    text = """
@pixel(units=10)
def a(x, y):
    height = x
    tone = y
    return height, tone
@pixel(units=10)
def b(x, y):
    return {"height": x, "color": (255, 128, 0)}
@pixel(units=10, out="color")
def c(x, y):
    return 255, 128, 0
@pixel
def d(u, v):
    return u * v
p, q = a().tone, b().height
r = b().color * 1
s = c() * 1
w = d() * 1
"""
    p, q, r, s, w = run(text, "p", "q", "r", "s", "w")
    x, y = place()
    assert np.abs(p - 10 * y).max() < 1e-4 and np.abs(q - 10 * x).max() < 1e-4 and np.abs(w - x * y).max() < 1e-5
    assert np.abs(r[..., :3] - s[..., :3]).max() < 1e-6 and abs(r[0, 0, 1] - 0.2158) < 1e-3 and r[0, 0, 0] == 1


def test_python_rules_for_numbers():
    text = """
@pixel(units=8, out="a b c d e f g h")
def f(x, y):
    v = x - 4
    n = 0
    while n < 3:
        n += 1
    s = 0
    for i in range(6, 0, -2):
        s += i
    t = u = 2
    t **= 3
    return v % 3, v // 3, n + s, t + u, 1 if 2 < x < 5 else 0, math.sqrt(abs(v)), smoothstep(2, 6, x), (x > 4 and not y > 4) + 0
r = f()
"""
    got = run(text + "\n".join(f"o{k} = r.{k}" for k in "abcdefgh"), *[f"o{k}" for k in "abcdefgh"])
    x, y = place(units=8)
    v, t = x - 4, np.clip((x - 2) / 4, 0, 1)
    want = [v % 3, v // 3, 0 * x + 15, 0 * x + 10, (2 < x) & (x < 5), np.sqrt(abs(v)), t * t * (3 - 2 * t), (x > 4) & (y <= 4)]
    for k, (a, b) in enumerate(zip(got, want)):
        assert np.abs(a - b).max() < 1e-4, k


@pytest.mark.parametrize("call", ["fbm(x, y, 5, 5, 1)", "noise(x, y, 9, 3, 2)", "fbm(x, y, 40, 3, 4, octaves=3)", "noise(x, y, 100, 90, 3)", "scoop(x, y, 9, 7, 1)", "cells(x, y, 8, 5)[0]"])
def test_noise_repeats_in_both_directions(call):
    call = "cell(x, y)" if "cells" in call else call
    text = f"@helper\ndef cell(x, y):\n    d, who = cells(x, y, 8, 5)\n    return d\n@pixel(units=64)\ndef f(x, y):\n    return {call}\n@pixel(units=64)\ndef g(x, y):\n    x, y = x + 64, y - 64\n    return {call}\na = f()\nb = g()\n"
    a, b = run(text, "a", "b", n=256)
    assert np.abs(a - b).max() < 2e-3 and a.std() > 0.03
    for v in (a, a.T):
        step = np.abs(np.diff(v, axis=1)).mean(0)
        assert np.abs(v[:, 0] - v[:, -1]).mean() < 1.6 * step.max()


def test_noise_is_as_large_as_it_says_and_fades_out_before_it_flickers():
    text = "@pixel(units=128, out=\"a b\")\ndef f(x, y):\n    return noise(x, y, 8, 8, 1), noise(x, y, 0.4, 0.4, 1)\ns = f()\na = s.a\nb = s.b\n"
    a, b = run(text, "a", "b", n=256)
    assert 0.2 < a.std() < 0.6 and abs(a.mean()) < 0.1 and np.abs(a).max() < 1.6 and b.std() < 1e-6
    c = (a[:, 8:] * a[:, :-8]).mean() / a.var(), (a[:, 32:] * a[:, :-32]).mean() / a.var()      # 4 and 16 units on
    assert c[0] > 0.2 and abs(c[1]) < 0.25


def test_seed_and_the_recipes_seed_change_the_noise():
    text = "@pixel\ndef f(x, y):\n    return fbm(x, y, 0.2, 0.2, 1) + rnd(floor(8 * x), 1, 2)\na = f()\nb = f(seed=5)\nc = f()\n"
    a, b, c = run(text, "a", "b", "c")
    d = run("seed = 9\n" + text, "a")
    assert np.array_equal(a, c) and np.abs(a - b).mean() > 0.05 and np.abs(a - d).mean() > 0.05


def test_two_recipes_with_the_same_name_and_the_ir_alone():
    """the function belongs to its recipe, and the IR holds all it needs"""
    from patina.core.registry import get_registry
    from patina.lang.ir import validate_structure

    one, two = (compile_recipe(f"@pixel\ndef f(x, y):\n    return x + {k}\na = f()\n", "t.pat") for k in (1, 2))
    doc = json.loads(json.dumps(one.ir))
    assert not validate_structure(doc) and one.ir_hash != two.ir_hash
    get_registry().own.clear()                                                        # as in another process
    x, _ = place()
    assert np.abs(evaluate(doc, size=(64, 64), outputs=["a"]).fields["a"] - x - 1).max() < 1e-5
    assert np.abs(evaluate(two.ir, size=(64, 64), outputs=["a"]).fields["a"] - x - 2).max() < 1e-5
    from patina.core.evaluator import EvaluationError
    next(iter(doc["own"].values()))["wgsl"] += "// changed"
    get_registry().own.clear()
    with pytest.raises(EvaluationError):
        evaluate(doc, size=(64, 64), outputs=["a"])
    assert not [n for n in get_registry().names() if n.startswith("own_")]


F = "@pixel\ndef f(x, y):\n    "


@pytest.mark.parametrize("text, words", [
    (F + "return x + b\na = f()", ["E202", "'b' is not known in f()", "fields of the recipe"]),
    (F + "return foo(x)\na = f()", ["E201", "foo() is not known", "scoop"]),
    (F + "return fine_detail(size=0.1).tone\na = f()", ["called outside"]),
    (F + "return x, y + 1\na = f()", ["no names", "out=\"height id edge\""]),
    ("@pixel(out=\"a b\")\ndef f(x, y):\n    if x > 0.5:\n        return x\n    return x, y\na = f()", ["1 values here", "a b"]),
    ("t = [[(1, 2)], [(3, 4, 5)]]\n" + F + "return t[0][0][1]\na = f()", ["differ in length", "2 to 3"]),
    ("t = [(1, 2), (3, 4)]\n" + F + "a, b, c = t[0]\n    return a\nq = f()", ["3 names on the left, 2 numbers"]),
    ("t = [(1, 2), (3, 4)]\n" + F + "return 1 + noise(t[0], y, 1, 1)\nq = f()", ["row of 2 numbers", "t[0][0]"]),
    (F + "return noise(x, y)\na = f()", ["E213", "missing sx, sy", "in units"]),
    (F + "c = (1, 2, 3)\n    if c > 2:\n        return 1\n    return 0\na = f()", ["c holds 3 numbers", "c[0]", "c.r"]),
    (F + "c = \"red\"\n    return x\na = f()", ["numbers only"]),
    (F + "return noise(x, y, \"#ff0000\", 1)\na = f()", ["is a colour, three numbers"]),
    (F + "c = (1, 2, 3) + (4, 5)\n    return c[0]\na = f()", ["3 numbers and 2 numbers do not go together"]),
    (F + "if cells(x, y, 0.1, 1) < 0.1:\n        return 1\n    return 0\na = f()", ["cells() gives 2 numbers", "d, who = cells(x, y, 0.1, 1)"]),
    ("@pixel(out=\"height\")\ndef f(x, y):\n    d = cells(x, y, 0.1, 1)\n    return 1 + 0.1 * d\na = f()", ["height is given as one number, here it gets 2", "d, who = cells"]),
    (F + "c = (1, 2, 3)\n    return c[3]\na = f()", ["holds 3 numbers", "[0] to [2]"]),
    (F + "c = (1, 2, 3)\n    c = (1, 2)\n    return c[0]\na = f()", ["c holds 3 numbers above and would get 2"]),
    ("@pixel\ndef f(x):\n    return x\na = f()", ["first two arguments"]),
    ("@fast\ndef f(x, y):\n    return x\na = f()", ["decorator", "@pixel"]),
    ("@helper\ndef f(x, y):\n    return x\na = f(1, 2)", ["only @pixel functions call it"]),
    ("@helper\ndef g(x):\n    return g(x)\n" + F + "return g(x)\na = f()", ["calls itself"]),
    ("@pixel\ndef f(x, y, m):\n    return m\na = f()", ["E203", "missing input 'm'"]),
    ("m = fbm(freq=4)\n@helper\ndef g(x):\n    return x + m\n" + F + "return g(x)\na = f()", ["is a field", "m(x, y)", "hand it in"]),
    ("m = fbm(freq=4)\n" + F + "return m(x)\na = f()", ["is a field", "m(x, y - 2)"]),
])
def test_what_does_not_work_says_why(text, words):
    said, span = problem(text)
    assert all(w in said for w in words), said
    assert span is not None and 1 <= span[0] <= text.count("\n") + 1


def test_a_loop_without_an_end_stops():
    a = run("@pixel\ndef f(x, y):\n    n = 0\n    while True:\n        n += 1\n    return n\na = f()\n", "a", n=16)
    assert a.max() == 4096


def test_ids_can_be_compared():
    """one piece, some pieces, every third piece: masks, as one would write it in Python"""
    text = """
t = tiles(count=(4, 4))
i = t.id
a = t.id == 3
b = t.id != 3
c = t.id in [2, 5, 7]
d = t.id % 3 == 1
e = 1 if t.id > 8 else 0
f = 0
for k in range(1, 4):
    f = max(f, t.id == k)
"""
    i, a, b, c, d, e, f = run(text, *"iabcdef")
    i = i.astype(int)
    for got, want in ((a, i == 3), (b, i != 3), (c, np.isin(i, [2, 5, 7])), (d, i % 3 == 1), (e, i > 8), (f, (i >= 1) & (i < 4))):
        assert np.array_equal(got, want.astype(np.float32))


def test_while_outside_of_pixel_functions():
    a = run("""
xs, x = [], 0
while x < 1:
    x += 0.3
    if x > 0.8:
        break
    xs.append(x)
a = fbm(freq=4) * 0 + len(xs) + sum(xs)
""", "a", n=16)
    assert np.abs(a - 2.9).max() < 1e-5
    said, _ = problem("f = fbm(freq=4)\nwhile f > 0.5:\n    f = f * 0.5")
    assert "while needs a yes or no" in said
    said, _ = problem("a = 0\nwhile True:\n    a += 1")
    assert "E2" in said


def test_a_field_can_be_read_at_another_place():
    """h(x, y - 2): bilinear, round the border as the picture repeats; in helpers too; colours give three numbers, ids are not mixed"""
    text = """
h = fbm(freq=6, seed=3)
t = tiles(count=(4, 4))
c = mix("#204080", "#ff8000", h)
@helper
def above(x, y, by):
    return h(x, y - by)
@pixel(units=64, out="up half red who same")
def f(x, y):
    r, g, b = c(x + 3, y)
    return above(x, y, 2), h(x + 0.5, y), r + 0 * g * b, t.id(x - 5, y), h
s = f()
up = s.up
half = s.half
red = s.red
who = s.who
same = s.same
i = t.id
""" + "fine = c * 1"
    h, up, half, red, who, same, i, c = run(text, "h", "up", "half", "red", "who", "same", "i", "fine")
    assert np.abs(up - np.roll(h, 2, 0)).max() < 1e-5 and np.array_equal(same, h)
    assert np.abs(half - (h + np.roll(h, -1, 1)) / 2).max() < 1e-5
    assert np.array_equal(who.astype(int), np.roll(i.astype(int), 5, 1))
    c = np.roll(c[..., 0], -3, 1)
    assert np.abs(red - 255 * np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)).max() < 0.01


def test_a_strip_does_not_look_over_its_top_edge():
    text = "h = fbm(freq=6, seed=3)\n@pixel(units=64)\ndef f(x, y):\n    return h(x, y - 4)\na = f()\nmaterial(tile=\"x\", base=surface(albedo=a, roughness=0.8))\n"
    h, a = run(text, "h", "a")
    assert np.abs(a[4:] - h[:-4]).max() < 1e-5 and np.abs(a[:4] - h[0]).max() < 1e-5


def test_a_helper_sees_the_recipe_and_not_the_arguments_of_its_caller():
    a = run("""
size = 2
rows = [1, 2, 3]
@helper
def twice(x):
    return x * size + len(rows) + rows[0]
@pixel
def f(x, y, size, rows):
    return twice(1) + 100 * size + 1000 * rows[1]
a = f(size=5, rows=[7, 9])
""", "a", n=16)
    assert np.all(a == 2 + 3 + 1 + 500 + 9000)


def test_knobs_and_tables_do_not_make_a_new_shader():
    """a graphics driver needs seconds for a new shader: turning a knob or adding a row must not cost that"""
    text = "wide = {}\nrows = {}\n@pixel(units={})\ndef f(x, y):\n    d = 9\n    for a, b in rows:\n        d = min(d, abs(x - a) + b * wide)\n    return d\na = f()\n"
    one, two = (compile_recipe(text.format(*v), "t.pat").ir for v in ((1, "[(1, 2)]", 64), (2.5, "[(1, 2), (3, 4), (5, 1)]", 128)))
    assert list(one["own"]) == list(two["own"]) and one["nodes"] != two["nodes"]


def test_an_error_elsewhere_is_reported_once():
    r = compile_recipe("n = fbm(freq=4, wrong=1)\n" + F + "return n(x, y) + n\na = f()\n" + TAIL, "t.pat")
    assert len([d for d in r.diagnostics if d.is_error]) == 1, r.diagnostics


LISTS = """
knots = [[(1, 2), (3, 4)], [], [(5, 6)]]
uneven = [[1, 2, 3], [4], []]
rows = [(1, 2), (3, 4)]
places = [(1, (2, 3)), (4, (5, 6))]
"""


@pytest.mark.parametrize("body, value", [
    ("s = 0; [for a, b in knots[0]:] s += a * b", 14), ("s = 0; [for i in range(len(knots)):] [for j, (a, b) in enumerate(knots[i]):] s += (i + 1) * a + j", 20),
    ("s = knots[2][0][1] + len(knots[0]) + len(knots[1]) + knots[0][-1][0]", 11), ("a, b = knots[0][1]; s = a * 10 + b", 34),
    ("s = uneven[1][0] + len(uneven) + len(uneven[2]); [for v in uneven[0]:] s += v", 13), ("s = 0; [for v in rows[1]:] s += v", 7),
    ("s = 0; [for a, (b, c) in places:] s += a * 100 + b * 10 + c", 579), ("s = 0; [for q in rows:] s += q[0] * q[1]", 14),
    ("s = 0; [for i, q in enumerate(rows):] a, b = q; s += i * a + b + q[-1]", 15), ("s = 0; [for t in (1, 2, 5):] s += t if t != 2 else 0", 6),
    ("u = 3; s = 0; [for a, b in ((u, 1), (u + 1, 2)):] s += a * b", 11), ("s = 0; [for (a, b), c in zip(rows, (10, 20)):] s += (a + b) * c", 170),
    ("s = 0; [for i, t in enumerate([4, 6], 1):] s += i * t", 16), ("s = length(3, 4) + step(1, 2)", 6)])
def test_lists_as_one_would_write_them(body, value):
    lines, deep = [], 0
    for part in body.split("; "):
        while part.startswith("["):
            head, part = part[1:].split("] ", 1)
            lines.append("    " * (deep + 1) + head)
            deep += 1
        lines.append("    " * (deep + 1) + part)
    text = LISTS + "@pixel(units=8)\ndef f(x, y):\n" + "\n".join(lines) + "\n    return s\nout = f()\n" + "material(relief=0.01, base=surface(albedo=0.5, height=out))\n"
    r = compile_recipe(text, "t.pat")
    assert r.ok, (text, r.diagnostics)
    ref = r.ir["names"]["out"]
    got = evaluate({**r.ir, "outputs": {"v": ref if "." in ref else ref + ".out"}}, size=(16, 16), outputs=["v"]).fields["v"]
    assert np.allclose(got, value), text


@pytest.mark.parametrize("body, says", [("for q in rows:\n        return q + 1 if q else 0\n    return 0", "q holds 2 numbers"),
                                        ("for a, b, c in rows:\n        return a\n    return 0", "2 numbers in a row, 3 names"), ("return knots[0]", "is a list")])
def test_rows_are_not_numbers(body, says):
    r = compile_recipe(LISTS + "@pixel(units=8)\ndef f(x, y):\n    " + body + "\nmaterial(relief=0.01, base=surface(albedo=0.5, height=f()))\n", "t.pat")
    assert not r.ok and says in " ".join(d.message for d in r.diagnostics), r.diagnostics


SEVERAL = """
stripes = [(0, 40, "#102030"), (40, 128, "#c0a080")]
segments = [((1, 2), (3, 4)), ((5, 6), (7, 8))]
paints = ["#000000", "#ff8040"]
rust = "#804020"
rows = [(1, 2), (3, 4)]
bent = [[(1, 2)], [(3, 4), (5, 6)]]
k = 2
half = k * 0 + 0.5
w = tiles(count=(4, 4))
flat = mix("#ffffff", "#ffffff", w.height)

@helper
def shade(col, by):
    return col * by, sum(col)

@helper
def total(rows, x):
    s = 0
    for a, b in rows:
        s += a * b
    return s + x

@helper
def pair(p, q=(10, 20)):
    return p + q

@helper
def near(f, x, y):
    return f(x + 1, y)
"""


@pytest.mark.parametrize("body, value", [
    ("c = (10, 20, 30); c = c * 2 + 1; s = c[0] + c.g * 100 + c[2] * 10000", 21 + 4100 + 610000), ("c = 0; c = c + (1, 2, 3); s = c.r + 10 * c.g + 100 * c.b", 321),
    ("c = mix((0, 0, 0), rust, 0.5); s = c[0] + c[1] * 1000", 64 + 32000), ("r, g, b = paints[1]; s = r + g * 1000 + b * 1000000", 255 + 128000 + 64000000),
    ("c = (1, 2, 3) if 2 > 1 else (4, 5, 6); s = c[0] + c[-1]", 4), ("c = (1, 5, 3); s = max(c) * 100 + min(c) * 10 + sum(c)", 519), ("c = (3, 4); s = length(c)", 5),
    ("s = 0; [for a, b, col in stripes:] s += a + b + col[2]", 40 + 40 + 128 + 48 + 128), ("s = 0; [for (x0, y0), (x1, y1) in segments:] s += x0 * y1 + y0 * x1", 4 + 6 + 40 + 42),
    ("s = 0; [for p, q in segments:] d = q - p; s += length(d) ** 2", 16), ("p, q = segments[1]; s = p[0] * 10 + q[1]", 58), ("s = segments[0][1][0]", 3),
    ("a, col = 5, (1, 2, 3); s = a + col[1]", 7), ("c = (0, 0, 0); c[1] = 7; c[0] += 2; s = c[0] * 10 + c[1]", 27), ("c = (1, 2, 3); i = 2; s = c[i] + c[i - 1]", 5),
    ("c, t = shade((1, 2, 3), 10); s = c[2] + t", 36), ("s = total(rows, 1)", 15), ("s = sum(pair((1, 2)))", 33), ("s = sum(pair((1, 2), (3, 4))) + sum(pair((1, 1)))", 42), ("s = near(w.height, x, y) * 0 + 4", 4),
    ("c = flat; s = c[0] + c[1] + c[2]", 765), ("c = flat(x + 1, y); s = c.r", 255), ("c = clamp((-1, 0.5, 3), 0, 1); s = c[0] + c[1] + c[2]", 1.5),
    ("best = (0, 0); [for a, b in rows:] best = (a, b) if a > best[0] else best; s = best[0] * 10 + best[1]", 34), ("c = (1, 2); d = c; c = (c[1], c[0]); s = c[0] * 10 + d[0]", 21),
    ("s = 0; [for col in (rust, paints[1]):] s += col[0]", 383), ("s = 0; [for v in rust:] s += v", 224), ("c = rust; [while c.r > 20:] c *= 0.5; s = c[0]", 16),
    ("bars = [(1, 2, 3), (4, 5, 6)]; s = len(bars); [for a, b, c in bars:] s += a * c", 29), ("if_ = x > 100; c = (1, 2, 3) if if_ else 4; s = c[2]", 4), ("s = cells(x, y, 4, 1)[1] * 0 + box(0, 0, 3, 2) * 10 + box(5, 0, 3, 2)", -18), ("s = 0; [for i, (a, col) in enumerate(((1, rust), (2, rust))):] s += i * a + col[1]", 130)])
def test_a_name_may_hold_a_colour_a_place_a_row(body, value):
    lines, deep = [], 0
    for part in body.split("; "):
        if part.startswith("s = ") and deep:
            deep = 0
        while part.startswith("["):
            head, part = part[1:].split("] ", 1)
            lines.append("    " * (deep + 1) + head)
            deep += 1
        lines.append("    " * (deep + 1) + part)
    got = run(SEVERAL + "@pixel(units=8)\ndef f(x, y):\n" + "\n".join(lines) + "\n    return s\nout = f()\n", "out", n=16)
    assert np.allclose(got, value, rtol=1e-5), (np.unique(got)[:4], lines)


def test_three_returned_numbers_are_a_colour_and_two_a_place():
    text = """
@pixel(units=8)
def f(x, y):
    tint = mix("#ff0000", (255, 255, 0), x / 8)
    if y > 4:
        return 1, tint
    return 0, (0, 0, 255)
""".replace("@pixel(units=8)", '@pixel(units=8, out="height tint")') + "s = f()\nh = s.height\nc = s.tint\n"
    h, c = run(text, "h", "c")
    x, y = place(units=8)
    assert np.array_equal(h, (y > 4).astype(np.float32)) and c.shape[-1] >= 3
    assert np.allclose(c[y > 4][:, 0], 1) and np.allclose(c[y < 4][:, 2], 1) and np.allclose(c[y < 4][:, 0], 0)


def test_box_is_below_zero_inside():
    """the convention everybody knows"""
    d = run("@pixel(units=20)\ndef f(x, y):\n    return box(x - 10, y - 10, 5, 3)\na = f()\n", "a")
    x, y = place(units=20)
    inside = (abs(x - 10) < 5) & (abs(y - 10) < 3)
    assert np.array_equal(d < 0, inside) and abs(d.min() + 3) < 0.2


def test_the_same_function_twice_is_no_mistake_and_its_signature_names_the_place():
    r = compile_recipe("@pixel\ndef f(x, y, k):\n    return k * noise(x, y, 0.1, 0.1, 1)\na = f(k=1)\nb = f(k=1)\nc = a + b\n", "t.pat", require_material=False)
    assert r.ok and not [d for d in r.diagnostics if d.code == "W270"]
    r = compile_recipe("@pixel\ndef f(x, y, k):\n    return k\na = f(k=1, x=2)\n", "t.pat", require_material=False)
    bad = [d for d in r.diagnostics if d.code == "E202"]
    assert bad and "the first two of the def, x and y, are the place" in bad[0].hint


def test_whole_numbers_divide_exactly():
    """a card's 14 / 7 may be a little below 2; then the noise would not meet itself at the border"""
    a, b, c = run("@pixel(units=512, out=\"a b c\")\ndef f(x, y):\n    n, m = floor(x) - 200, floor(y) + 1\n    return abs(n // m * m + n % m - n), n % m >= m or n % m < 0, abs(floor(x) * m // m - floor(x)) + abs(n % -m + (-n) % m)\n"
                  "s = f()\na = s.a\nb = s.b\nc = s.c\n", "a", "b", "c", n=512)
    assert not a.any() and not b.any() and not c.any()
