"""Arithmetic nodes end to end: recipe operators compile to them, Gray/Color broadcasting,
safe division, and the evaluator's type errors. The generic property checks cover the rest."""

from __future__ import annotations

import numpy as np
import pytest

from patina.core.evaluator import Evaluator, EvaluationError
from patina.core.registry import get_registry
from patina.lang import compile_recipe


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def _render(ev, text, name, size=64):
    res = compile_recipe(text, "t.pat", registry=get_registry())
    assert res.ok, [d.to_json() for d in res.diagnostics]
    return ev.evaluate(res.ir, size=(size, size), outputs=[name]).fields[name], res.ir


def test_operators_broadcast_gray_to_color(ev):
    text = 'n = perlin(freq=4, seed=11)\nc = n * 0.5 + "#808080"\nm = max(n, 0.25) - -n\n'
    c, ir = _render(ev, text, "c")
    types = [x["type"] for x in ir["nodes"]]
    assert {"mul", "add", "max", "sub", "neg"} <= set(types)
    assert all(x["version"] == get_registry().lookup(x["type"]).version for x in ir["nodes"])
    n, _ = _render(ev, text, "n")
    grey = 0.21586050  # sRGB #808080 in linear, float32
    want = n * np.float32(0.5) + np.float32(grey)
    assert c.shape == (64, 64, 4) and np.all(c[..., 3] == 1.0)
    for ch in range(3):
        np.testing.assert_allclose(c[..., ch], want, atol=1e-6)
    m, _ = _render(ev, text, "m")
    np.testing.assert_allclose(m, np.maximum(n, 0.25) + n, atol=1e-6)


def test_functions_abs_pow_clamp(ev):
    text = "n = perlin(seed=12)\na = abs(n - 0.5)\np = n.pow(2)\nc = clamp(n, 0.4, 0.6)\n"
    n, _ = _render(ev, text, "n")
    a, _ = _render(ev, text, "a")
    np.testing.assert_allclose(a, np.abs(n - np.float32(0.5)), atol=1e-6)
    p, _ = _render(ev, text, "p")
    np.testing.assert_allclose(p, n * n, atol=1e-5)
    c, _ = _render(ev, text, "c")
    assert c.min() >= 0.4 and c.max() <= 0.6


def test_division_by_zero_stays_finite(ev):
    d, _ = _render(ev, "n = perlin(seed=13)\nz = n - n\nd = n / z\n", "d")
    assert np.isfinite(d).all() and np.abs(d).max() <= 1e6 * 1.0001


def test_color_with_vec2_is_e204(ev):
    doc = {"patina_ir": 1, "kind": "material", "seed": 0, "wrap": True, "outputs": {"o": "n2.out"},
           "nodes": [{"id": "n0", "type": "__feed__", "version": 1, "params": {}, "inputs": {}},
                     {"id": "n1", "type": "__feed__", "version": 1, "params": {}, "inputs": {}},
                     {"id": "n2", "type": "add", "version": 1, "params": {},
                      "inputs": {"a": "n0.out", "b": "n1.out"}}]}
    feeds = {"n0": {"out": np.ones((64, 64, 4), np.float32)}, "n1": {"out": np.ones((64, 64, 2), np.float32)}}
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(doc, size=(64, 64), feeds=feeds)
    assert e.value.diagnostics[0]["code"] == "E204" and "Color and Vec2" in e.value.diagnostics[0]["message"]


def test_vec3_is_not_color(ev):
    """Inputs match by field type, not texture format (internals 2.5)."""
    doc = {"patina_ir": 1, "kind": "material", "seed": 0, "wrap": True, "outputs": {"o": "n1.out"},
           "nodes": [{"id": "n0", "type": "__feed__", "version": 1, "params": {}, "inputs": {}},
                     {"id": "n1", "type": "levels", "version": 1, "params": {}, "inputs": {"x": "n0.out"}}]}
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(doc, size=(64, 64), feeds={"n0": {"out": (np.zeros((64, 64, 4), np.float32), "Vec3")}})
    assert e.value.diagnostics[0]["code"] == "E204"


def test_arithmetic_is_no_longer_pending():
    from patina.lang.sig import merged_sig

    for n in ("add", "sub", "mul", "div", "neg", "min", "max"):
        s = merged_sig(n, get_registry())
        assert s.available and s.version == 1
