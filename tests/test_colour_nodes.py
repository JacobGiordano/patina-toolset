"""Colour nodes: blend formulas against hand-computed values, ramp stops, hsv, split/combine,
and the compiler's colour-stop lists. The generic property checks cover the rest."""

from __future__ import annotations

import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry, hex_to_linear
from patina.lang import compile_recipe
from patina.testing import properties as P


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def _run(ev, name, params, inputs, size=16):
    d = get_registry().lookup(name)
    return P.run_node(ev, d, d.full_params(params), inputs, (size, size))


def _g(v, size=16):
    return np.full((size, size), v, np.float32)


# base a, top b -> expected, by hand (W3C / image-editor definitions)
BLEND_CASES = [
    ("normal", 0.2, 0.7, 0.7),
    ("add", 0.2, 0.7, 0.9),
    ("subtract", 0.2, 0.7, -0.5),
    ("multiply", 0.5, 0.4, 0.2),
    ("screen", 0.5, 0.4, 0.7),              # 1 - 0.5 * 0.6
    ("overlay", 0.25, 0.6, 0.3),            # a <= 0.5: 2ab
    ("overlay", 0.75, 0.6, 0.8),            # 1 - 2 * 0.25 * 0.4
    ("soft_light", 0.5, 0.25, 0.375),       # a - (1 - 2b) a (1 - a) = 0.5 - 0.5 * 0.25
    ("soft_light", 0.64, 0.75, 0.72),       # a + (2b - 1)(sqrt(a) - a) = 0.64 + 0.5 * 0.16
    ("soft_light", 0.2, 0.75, 0.2 + 0.5 * (((16 * 0.2 - 12) * 0.2 + 4) * 0.2 - 0.2)),
    ("min", 0.2, 0.7, 0.2),
    ("max", 0.2, 0.7, 0.7),
    ("difference", 0.2, 0.7, 0.5),
]


@pytest.mark.parametrize("mode,a,b,want", BLEND_CASES)
def test_blend_modes_by_hand(ev, mode, a, b, want):
    out = _run(ev, "blend", {"mode": mode}, {"base": _g(a), "top": _g(b)})["out"]
    np.testing.assert_allclose(out, want, atol=1e-6)


def test_blend_opacity_and_mask(ev):
    m = _g(0.5)
    out = _run(ev, "blend", {"mode": "multiply", "opacity": 0.5},
               {"base": _g(0.8), "top": _g(0.5), "mask": m})["out"]
    # k = 0.25: 0.8 * 0.75 + 0.4 * 0.25
    np.testing.assert_allclose(out, 0.7, atol=1e-6)


def test_blend_gray_over_color_is_color(ev):
    base = np.ones((16, 16, 4), np.float32) * np.array([0.2, 0.4, 0.6, 1.0], np.float32)
    out = _run(ev, "blend", {"mode": "add"}, {"base": base, "top": _g(0.1)})["out"]
    assert out.shape == (16, 16, 4)
    np.testing.assert_allclose(out[0, 0], [0.3, 0.5, 0.7, 1.0], atol=1e-6)


def test_ramp_stops_positions_and_modes(ev):
    x = np.linspace(0, 1, 16 * 16, dtype=np.float32).reshape(16, 16)
    stops = [[0.0, 0.0, 0.0, 0.0], [0.5, 1.0, 0.0, 0.0], [0.5, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0]]
    lin = _run(ev, "ramp", {"stops": stops}, {"x": x})["out"]
    below, above = x < 0.5, x >= 0.5
    np.testing.assert_allclose(lin[below][:, 0], x[below] / 0.5, atol=1e-5)   # black -> red
    assert np.all(lin[above][:, 0] == 0.0)                                      # hard edge at 0.5
    const = _run(ev, "ramp", {"stops": stops, "interpolation": "constant"}, {"x": x})["out"]
    assert np.all(const[below][:, 0] == 0.0) and np.all(const[above & (x < 1)][:, 1] == 1.0)


def test_hsv_hue_shift_and_saturation(ev):
    red = np.zeros((16, 16, 4), np.float32)
    red[..., 0] = red[..., 3] = 1.0
    out = _run(ev, "hsv", {"hue": 1.0 / 3.0}, {"x": red})["out"]
    np.testing.assert_allclose(out[0, 0, :3], [0.0, 1.0, 0.0], atol=1e-4)
    grey = _run(ev, "hsv", {"saturation": 0.0}, {"x": red})["out"]
    np.testing.assert_allclose(grey[0, 0, :3], [1.0, 1.0, 1.0], atol=1e-4)  # sRGB value of red is 1
    same = _run(ev, "hsv", {}, {"x": red * np.float32(0.3)})["out"]
    np.testing.assert_allclose(same[0, 0, :3], [0.3, 0.0, 0.0], atol=1e-5)


def test_split_combine_round_trip(ev):
    c = np.random.default_rng(5).random((16, 16, 4), dtype=np.float32)
    c[..., 3] = 1.0
    parts = _run(ev, "split", {}, {"x": c})
    back = _run(ev, "combine", {}, {"r": parts["r"], "g": parts["g"], "b": parts["b"]})["out"]
    np.testing.assert_array_equal(back, c)
    np.testing.assert_allclose(_run(ev, "grayscale", {}, {"x": c})["out"],
                               c[..., 0] * 0.2126 + c[..., 1] * 0.7152 + c[..., 2] * 0.0722, atol=1e-6)


def test_recipe_colour_constructs():
    reg = get_registry()
    text = ('n = perlin(freq=6, seed=31)\n'
            'a = mix("#2f5d3a", "#3d7048", n)\n'
            'b = ramp(n, ["#3b1d10", "#7a3b17", "#b5651d"])\n'
            'c = n.ramp([(0, "#000000"), (0.8, "#ffffff")], interpolation="smooth")\n'
            'd = blend(a, n, mode="overlay", opacity=0.5)\n'
            'e = combine(n, 0.5, n.invert()).hsv(hue=0.1)\n'
            'f = split(e).g + grayscale(b)\n')
    res = compile_recipe(text, "c.pat", registry=reg)
    assert res.ok, [d.to_json() for d in res.diagnostics]
    stops = next(n for n in res.ir["nodes"] if n["type"] == "ramp")["params"]["stops"]
    assert stops[0][0] == 0.0 and stops[2][0] == 1.0 and stops[1][0] == 0.5
    assert stops[1][1:] == list(hex_to_linear("#7a3b17"))
    bad = {
        'b = ramp(perlin(), "#ffffff")\n': ("E204", "list of colours"),
        'b = ramp(perlin(), ["#ffffff", (0.5, "#000000")])\n': ("E204", "a position or none"),
        'b = ramp(perlin(), [(0.6, "#ffffff"), (0.5, "#000000")])\n': ("E205", "must not go down"),
        'b = ramp(perlin(), ["#fffffz"])\n': ("E205", "not a colour"),
        'b = ramp(perlin(), [(1.5, "#ffffff")])\n': ("E205", "outside 0 to 1"),
    }
    for t, (code, words) in bad.items():
        r = compile_recipe(t, "b.pat", registry=reg)
        assert not r.ok and r.diagnostics[0].code == code and words in r.diagnostics[0].message, \
            (t, [d.to_json() for d in r.diagnostics])
