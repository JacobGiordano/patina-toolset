"""patina/preview/tips.py: the one thing to change next. What it says to write must compile and must help."""

import re

import numpy as np
import pytest

from patina.core.evaluator import evaluate
from patina.lang import compile_recipe
from patina.preview import tips as T
from patina.preview.beside import stored

PLAIN = """
s = fbm(freq=5, octaves=3, seed=3)
material(base=surface(albedo="#8a7f70" * (0.9 + 0.2 * fbm(freq=3, seed=9)), roughness=0.8, height=smoothstep(0.35, 0.6, s)), relief=0.02)
"""


def rendered(text, n=512):
    res = compile_recipe(text, "t.pat")
    assert res.ok, res.diagnostics
    f = evaluate(res.ir, size=(n, n), outputs=["albedo", "height"]).fields
    h = f["height"] if f["height"].ndim == 2 else f["height"][..., 0]
    return (np.clip(stored(np.clip(f["albedo"][..., :3], 0, 1)), 0, 1) * 255 + 0.5).astype(np.uint8), h


def test_dirt_in_the_hollows_is_proposed_and_helps():
    a, h = rendered(PLAIN)
    m = T.look(a, a, h)
    assert "hollows" not in " ".join(T.next_step({**m, "spots": -0.1}))                 # an original without deep dark places (concrete, a stone wall)
    said = "\n".join(T.next_step({**m, "spots": -0.7, "fine": 20.0}))
    assert said.startswith("NEXT: dark places are missing") and "then:" not in said
    assert "hollows" not in " ".join(T.next_step({**m, "spots": -0.7, "dark_spots": -0.6}))      # the dark places are there, drawn as something else (a grille)
    layers = said[said.index("layers=["):said.index("\n  if they are things")]
    b, k = rendered(PLAIN.replace(", relief=", ", " + layers + ", relief="))
    assert T.look(a, b, k)["low"] < m["low"] - 0.05


def test_detail_up_close_is_proposed_and_helps():
    a, h = rendered(PLAIN)
    m = T.look(a, a, h)
    said = T.next_step({**m, "want": 12.0})[0]
    assert "smooth up close" in said
    by = re.search(r"multiply the albedo by (\(1 \+ .*?\)\))", said).group(1)
    d = re.search(r"d = (fine_detail\([^)]*\))", said).group(1)
    b, k = rendered(PLAIN.replace("material(", f"d = {d}\nmaterial(").replace("seed=9))", f"seed=9)) * {by}"))
    assert T.look(a, b, k)["fine"] > 1.5 * m["fine"]


def test_the_factor_makes_colours_right_that_are_wrong_everywhere():
    rng = np.random.default_rng(1)
    a = np.repeat(np.repeat(rng.integers(60, 200, (64, 64, 3)), 4, 0), 4, 1).astype(np.uint8)
    dark = (stored(((a / 255.0) ** 2.2 * [0.5, 0.55, 0.6]).astype(np.float32)) * 255).astype(np.uint8)
    m = T.look(a, dark, rng.random((256, 256)))
    said = T.next_step(m)[0]
    assert "the colours are off by" in said
    f = np.array([float(v) for v in re.search(r"rgb\(([^)]*)\)", said).group(1).split(",")])
    assert f == pytest.approx([2.0, 1 / 0.55, 1 / 0.6], rel=0.1)
    assert compile_recipe(f"material(base=surface(albedo=fbm(freq=4) * rgb({f[0]}, {f[1]}, {f[2]})))", "t.pat").ok


def test_paint_that_is_right_is_not_made_lighter_because_of_dark_gaps():
    a = np.full((256, 256, 3), 190, np.uint8)
    b = a.copy()
    a[::16], b[::16], b[1::16], b[2::16] = 60, 10, 10, 10                                   # the same paint, gaps three times as wide and black
    m = T.look(a, b, np.random.default_rng(1).random((256, 256)))
    assert m["factor"] == pytest.approx([1, 1, 1], abs=0.02) and m["average"] > 1.1
    said = " ".join(T.next_step({**m, "spots": 0}))
    assert "the light places already have the right colour" in said and "rgb(" not in said


def test_light_and_dark_in_the_wrong_place_and_nothing_wrong():
    y, x = np.mgrid[0:256, 0:256] / 256
    rng = np.random.default_rng(1)
    grain, h = rng.normal(0, 16, (256, 256)), rng.random((256, 256))
    pic = lambda v: np.repeat(np.clip(v + grain, 0, 255)[..., None], 3, 2).astype(np.uint8)
    a, b = pic(90 + 70 * x), pic(90 + 70 * y)
    m = T.look(a, b, h)
    assert "not where the original has them" in T.next_step(m)[0]
    assert "too alike" in T.next_step(T.look(a, pic(110 + 30 * x), h))[0]
    assert T.next_step(T.look(a, a, h))[0].startswith("NEXT: the numbers fit")


def test_a_flat_material_has_no_hollows():
    a = np.full((256, 256, 3), 120, np.uint8)
    assert "hollows" not in " ".join(T.next_step(T.look(a, a, np.full((256, 256), 0.5))))


def test_an_advice_that_changed_nothing_is_not_given_twice():
    a, h = rendered(PLAIN)
    m = {**T.look(a, a, h), "want": 12.0, "spots": -0.7}
    before = {}
    first, second, third = (T.next_step(m, before=before) for _ in range(3))
    assert len(before) == 2 and first[0] != second[0] and "nothing new by the numbers" in third[0]
    assert "still as before" in second[-1] and third[-1].count(";") == 1                          # both are named, none is asked for again
    assert T.next_step({**m, "want": 30.0}, before={"smooth": 0.95})[0].startswith("NEXT: it is smooth") is (1 - m["fine"] / 30 < 0.85 * 0.95)      # it helped: go on


def test_what_the_recipe_does_already_is_not_proposed():
    rng = np.random.default_rng(1)
    a = np.repeat(np.repeat(rng.integers(60, 200, (8, 8, 1)), 32, 0), 32, 1).repeat(3, 2).astype(np.uint8)
    m = T.look(a, a[::-1].copy(), rng.random((256, 256)))
    assert "multiply the albedo by (m_tone / m_mean)" in T.next_step(m, "# m_tone would help\n")[0]
    assert "already" in T.next_step(m, "a = m_tone / m_mean\n")[0]


def test_flat_places_of_the_original_ask_for_no_detail():
    rng = np.random.default_rng(1)
    a = rng.integers(80, 160, (256, 256, 3)).astype(np.uint8)
    b = a.copy()
    a[:, :128] = b[:, :128] = 0                                                                 # half of it is a hole
    m = T.look(a, b, rng.random((256, 256)))
    assert m["fine"] > 0.6 * m["want"]


def test_the_picture_keeps_what_was_advised(tmp_path):
    from PIL import Image

    from patina.preview.beside import advised, compare

    a, _ = rendered(PLAIN, 256)
    Image.fromarray(255 - a).save(tmp_path / "o.png")
    ir = compile_recipe(PLAIN, "t.pat").ir
    first, second = (compare(ir, tmp_path / "o.png", tmp_path / "r.compare.png", size=256)[0] for _ in range(2))
    nexts = [[t for t in s if t.startswith("NEXT")][0] for s in (first, second)]
    assert nexts[0] != nexts[1] and advised(tmp_path / "r.compare.png", "elsewhere/o.png") and not advised(tmp_path / "r.compare.png", "p.png")
    assert not advised(tmp_path / "none.png", "o.png")
