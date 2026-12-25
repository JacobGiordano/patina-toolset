"""Plain Python in recipes: what a person or a model would write in a script works."""

from __future__ import annotations

import numpy as np
import pytest

from patina.core.evaluator import evaluate
from patina.lang import compile_recipe


def run(text, *names, n=64):
    r = compile_recipe(text, "t.pat")
    assert r.ok, [f"{d.code} {d.message}" for d in r.diagnostics]
    res = evaluate(r.ir, size=(n, n), outputs=list(names))
    got = [np.asarray(res.fields[x]) for x in names]
    return got[0] if len(got) == 1 else got


def codes(text):
    return [d.code for d in compile_recipe(text, "t.pat").diagnostics]


def test_loops_lists_and_texts_build_a_layout():
    m = run("""
import math
rows = []
for i in range(4):
    if i % 2 == 1:
        continue
    x = 8 + 16 * i
    rows.append(f"box {x} 0 {x + 8:.1f} 64")
rows += [f"disc {32 + 20 * math.cos(a):.2f} {60 + math.sin(a)} r=1" for a in [0, math.pi] if a >= 0]
bars = layout(units=64, edge=0, parts="\\n".join(rows)).mask
""", "bars")
    m = m.reshape(64, 64, -1)[..., 0]
    assert m[20, 12] == 1 and m[20, 44] == 1 and m[20, 28] == 0 and m[60, 52] > 0.6


def test_per_pixel_questions_give_masks():
    a, b, c, d, e = run("""
x = gradient()
left = x < 0.5
mid = x > 0.25 and x <= 0.75
two = 0.8 if left else 0.2
out_ = not left
band = 0.25 < x < 0.5 or x > 0.9
""", "left", "mid", "two", "out_", "band")
    a, b, c, d, e = (v.reshape(64, 64, -1)[..., 0] for v in (a, b, c, d, e))
    assert set(np.unique(a)) == {0, 1} and np.allclose(a + d, 1)
    assert np.allclose(c, np.where(a == 1, 0.8, 0.2), atol=1e-6) and 0.4 < b.mean() < 0.6 and 0.25 < e.mean() < 0.45


def test_operators_match_numpy():
    x, sq, root, m, fl, neg = run("x = perlin(freq=3)\nsq = x ** 2\nroot = sqrt(x)\nm = (x * 5) % 1\nfl = (x * 5) // 1\nneg = floor(-x * 5)", "x", "sq", "root", "m", "fl", "neg")
    assert np.allclose(sq, x ** 2, atol=1e-5) and np.allclose(root, np.sqrt(np.maximum(x, 0)), atol=1e-4)
    assert np.allclose(m, (x * 5) % 1, atol=1e-4) and np.allclose(fl, np.floor(x * 5), atol=1e-4) and np.allclose(neg, np.floor(-x * 5), atol=1e-4)


def test_any_name_in_any_order():
    out = run("""
out = mix(smear, grain, split)
smear = 0.2 + 0 * perlin()
def grain_of(x):
    return x * late
grain = grain_of(1)
split = value_noise(freq=4).smear(length=0.01) * 0 + 0.5
late = 0.8
""", "out")
    assert np.allclose(out, 0.5, atol=1e-5)


def test_a_def_may_have_the_name_of_a_node_and_call_it():
    assert np.allclose(run("def blur(x, r=0.0):\n    return x.blur(r) + 1\ny = blur(0 * perlin())", "y"), 1)


def test_names_that_need_each_other_are_explained():
    r = compile_recipe("a = b + 1\nb = a + 1\n", "t.pat")
    assert not r.ok and r.diagnostics[0].code == "E201"


def test_colours_and_greys_go_into_each_other():
    r, g0, br = run("""
c = ramp(perlin(freq=2), ["#204060", "#e0a020"])
r = c.r
g0 = c[1]
br = mix(0, 1, c)
s = surface(albedo=perlin(), roughness=c, height="#808080")
""", "r", "g0", "br")
    assert not np.allclose(r, g0) and br.shape == r.shape


def test_numbers_out_of_range_are_adjusted_and_said():
    text = "x = fbm(freq=300, octaves=3.6)"
    assert codes(text) == ["W205", "W205"]
    r = compile_recipe(text, "t.pat")
    assert "256 is used" in " ".join(d.message for d in r.diagnostics) and "4 is used" in " ".join(d.message for d in r.diagnostics)
    assert np.allclose(run(text, "x"), run("x = fbm(freq=256, octaves=4)", "x"))


def test_defs_may_decide_and_return_early():
    a, b = run("""
def tone(kind, amount: float = 0.5, *, extra=0):
    if kind == "dark":
        return 0.1 + 0 * perlin()
    for i in range(10):
        amount += 0.01
        if i == 4:
            break
    return amount + extra + 0 * perlin()
a = tone("dark")
b = tone("light", extra=0.1)
""", "a", "b")
    assert np.allclose(a, 0.1) and np.allclose(b, 0.65)


def test_random_is_the_same_every_time():
    text = "import random\nrandom.seed(4)\nxs = [random.uniform(0, 1) for _ in range(5)]\ny = sum(xs) / len(xs) + 0 * perlin()\nz = max(xs) - min(xs) + 0 * perlin()"
    a, z = run(text, "y", "z")
    assert np.allclose(a, run(text, "y")) and 0 < a.flat[0] < 1 and z.flat[0] > 0.1


def test_layers_from_a_loop():
    r = compile_recipe("""
layers = []
for i, c in enumerate(["#800000", "#008000", "#000080"]):
    layers.append(layer(f"spot{i}", surface(albedo=c, roughness=0.5), mask=perlin(freq=2 + i, seed=i)))
material(base=surface(albedo="#808080", roughness=0.8, height=0), layers=layers)
""", "t.pat", require_material=True)
    assert r.ok, r.diagnostics


@pytest.mark.parametrize("text, code, words", [
    ("while True:\n    x = 1", "E217", "loop rounds"),
    ("import os", "E101", "only math and random"),
    ("x = open('f')", "E104", "reserved"),
    ("x = perlin().__class__", "E102", "not allowed"),
    ("x = 'a'.__class__", "E102", "not allowed"),
    ("x = [1, 2][5]", "E205", "no place"),
    ("if perlin():\n    x = 1", "E204", "per pixel"),
    ("for i in range(10 ** 9):\n    x = i", "E213", "more than"),
    ("x = 0\nfor i in range(3000):\n    for j in range(3000):\n        x += 1", "E217", "more than"),
    ("x = 'ab' * 10 ** 9", "E204", "cannot use"),
    ("x = 9 ** 9 ** 9", "E213", "large"),
    ("x = f'{1:99999999}'", "E205", "wide"),
    ("x = (lambda: 1)()", "E101", "only named functions"),
])
def test_what_has_no_meaning_is_still_refused(text, code, words):
    d = compile_recipe(text, "t.pat").diagnostics
    assert d and d[0].code == code and words in d[0].message + " " + (d[0].hint or ""), [(x.code, x.message) for x in d]


def test_negative_powers():
    text = "x = 0.5 + fbm(freq=4)\na = x.pow(-0.5)\nb = pow(x, -1)\nc = x ** -2\nd = pow(x - 1, -1)\n"
    assert codes(text + "material(base=surface(albedo=\"#808080\", roughness=0.3 * a, height=b + c + d))") == []
    x, a, b, c, d = (np.asarray(v, np.float64) for v in run(text, "x", "a", "b", "c", "d"))
    assert np.abs(a - x ** -0.5).max() < 1e-3 and np.abs(b - 1 / x).max() < 1e-3 and np.abs(c - x ** -2.0).max() < 4e-3
    assert np.isfinite(d).all() and d.max() <= 1.001e4                              # at and below 0: large, never infinite


def test_smoothstep_in_the_order_of_the_shader_languages():
    a, b = run("x = fbm(freq=4)\na = smoothstep(0.3, 0.7, x)\nb = smoothstep(x, 0.3, 0.7)\n", "a", "b")
    assert np.array_equal(a, b) and a.std() > 0.05


def test_colours_from_numbers():
    text = "x = fbm(freq=4)\na = rgb(1.5, 1, 0.25) * x\nb = rgb(120, 110, 90) * 1\nc = rgb(x, 0.5, 1 - x) * 1\nd = \"#786e5a\" * constant\n"
    a, b, c, d, x = run(text.replace("constant", "gradient().pow(0)"), "a", "b", "c", "d", "x")
    assert np.abs(a[..., :3] - x[..., None] * [1.5, 1, 0.25]).max() < 2e-3                            # linear light, also above 1
    assert np.abs(b[..., :3] - d[..., :3]).max() < 2e-3                                                # as in a paint program
    assert np.abs(c[..., 0] - x).max() < 2e-3 and np.abs(c[..., 2] - (1 - x)).max() < 2e-3
    assert codes("a = rgb(0.1, 0.2)\nmaterial(base=surface(albedo=a))") == ["E203"]
