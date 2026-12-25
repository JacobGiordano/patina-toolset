"""Vec2 components: v.x / v.y sugar for split_vec2, vec2(x, y), and per-board
offsets through warp(by=vec2(...)). The generated property tests cover tiling and references."""

import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.lang import compile_recipe

N = 64


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def recipe(ev, text, names, size=N):
    res = compile_recipe(text, "t.pat", registry=get_registry())
    assert res.ok, [str(d) for d in res.diagnostics]
    refs = [res.ir["names"][n] for n in names]
    r = ev.evaluate(res.ir, size=(size, size), outputs=refs)
    return [r.fields[x] for x in refs]


def test_dot_x_y_split_a_vec2(ev):
    uv, x, y = recipe(ev, "t = tiles(count=(4, 2))\nuv = t.uv\nx = t.uv.x\ny = t.uv.y\n", ["uv", "x", "y"])
    np.testing.assert_array_equal(x, uv[..., 0])
    np.testing.assert_array_equal(y, uv[..., 1])
    assert x.min() < 0.1 and x.max() > 0.9


def test_dot_x_on_a_node_with_a_vec2_default_output(ev):
    a, = recipe(ev, "a = vec2(perlin(seed=1), perlin(seed=2)).y\nb = perlin(seed=2)\n", ["a"])
    b, = recipe(ev, "b = perlin(seed=2)\n", ["b"])
    np.testing.assert_array_equal(a, b)


def test_vec2_round_trip(ev):
    a, b = recipe(ev, "p = perlin(seed=1)\nv = vec2(p, 1 - p)\na = v.x - p\nb = v.y + p\n", ["a", "b"])
    np.testing.assert_allclose(a, 0, atol=1e-7)
    np.testing.assert_allclose(b, 1, atol=1e-6)


def test_bad_component_is_e211():
    res = compile_recipe("v = tiles().uv.z\n", "t.pat", registry=get_registry())
    assert not res.ok
    d = res.diagnostics[0]
    assert d.code == "E211" and ".x and .y" in d.hint


def test_gray_has_no_x():
    res = compile_recipe("v = perlin().x\n", "t.pat", registry=get_registry())
    assert not res.ok and res.diagnostics[0].code == "E211"


def test_warp_by_per_board_offset_shifts_each_board_rigidly(ev):
    # a constant offset per board moves the whole board's grain by the same amount
    text = ("b = planks(count=(2, 4), seed=3)\n"
            "off = vec2(tile_random(b.id).value - 0.5, 0 * b.height)\n"
            "g = waves(freq=(5, 0))\n"
            "w = warp(g, by=off, amount=0.5)\n"
            "r = tile_random(b.id).value\nbid = b.id\n")
    w, r, ids, g = recipe(ev, text, ["w", "r", "bid", "g"], size=128)
    row = np.concatenate([g[0], g[0], g[0]]).astype(np.float64)
    xs = np.arange(-128, 256) + 0.5
    checked = 0
    for k in np.unique(ids)[:6]:
        m = ids == k
        _, cols = np.nonzero(m)
        sh = (float(r[m][0]) - 0.5) * 0.5 * 128          # texels: out(p) = g(p + d)
        want = np.interp(cols + 0.5 + sh, xs, row)
        assert np.abs(w[m] - want).max() < 1e-3
        checked += 1
    assert checked == 6
