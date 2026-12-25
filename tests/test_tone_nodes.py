"""Tone nodes: behaviour the generic property checks cannot see (curve shape, histogram accuracy,
mask coverage) and the compiler's handling of control-point lists."""

from __future__ import annotations

import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.lang import compile_recipe
from patina.testing import properties as P
from patina.tex.reference.tone import curve_eval, curve_table


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def _run(ev, name, params, x, size=64):
    d = get_registry().lookup(name)
    return P.run_node(ev, d, d.full_params(params), {"x": x}, (size, size))["out"]


def test_curve_passes_through_points_and_does_not_overshoot():
    pts = [(0.0, 0.1), (0.2, 0.15), (0.3, 0.9), (0.7, 0.95), (1.0, 0.2)]
    tab = curve_table(pts)
    xs = np.array([p[0] for p in pts], np.float32)
    np.testing.assert_allclose(curve_eval(xs, tab), [p[1] for p in pts], atol=1e-6)
    v = np.linspace(-0.5, 1.5, 4001, dtype=np.float32)
    y = curve_eval(v, tab)
    assert y.min() >= 0.1 - 1e-6 and y.max() <= 0.95 + 1e-6
    # monotone on each monotone run of points
    seg = (v >= 0.0) & (v <= 0.7)
    assert np.all(np.diff(y[seg]) >= -1e-6)
    seg = (v >= 0.7) & (v <= 1.0)
    assert np.all(np.diff(y[seg]) <= 1e-6)
    # flat outside the points
    assert np.all(y[v < 0] == np.float32(0.1)) and np.all(y[v > 1] == np.float32(0.2))


def test_curve_two_points_is_linear(ev):
    x = np.random.default_rng(1).random((64, 64), dtype=np.float32)
    out = _run(ev, "curve", {"points": [[0.0, 0.2], [1.0, 0.6]]}, x)
    np.testing.assert_allclose(out, 0.2 + 0.4 * x, atol=1e-6)


def test_auto_levels_hits_the_percentiles(ev):
    rng = np.random.default_rng(2)
    x = (0.3 + 0.2 * rng.random((128, 128))).astype(np.float32)
    out = _run(ev, "auto_levels", {"low": 0.05, "high": 0.95}, x, 128)
    assert abs(float(np.mean(out <= 0.0)) - 0.05) < 0.01
    assert abs(float(np.mean(out >= 1.0)) - 0.05) < 0.01
    lo, hi = np.percentile(x, [5, 95])
    mid = out[(x > lo + 0.01) & (x < hi - 0.01)]
    want = (x[(x > lo + 0.01) & (x < hi - 0.01)] - lo) / (hi - lo)
    assert np.abs(mid - want).max() < 0.01   # 256 bins over [min, max]


def test_auto_levels_color_shares_one_stretch(ev):
    rng = np.random.default_rng(3)
    c = np.ones((64, 64, 4), np.float32)
    c[..., 0] = 0.2 + 0.1 * rng.random((64, 64))
    c[..., 1] = 0.4 + 0.1 * rng.random((64, 64))
    c[..., 2] = 0.25
    out = _run(ev, "auto_levels", {"low": 0.0, "high": 1.0}, c)
    # one stretch for all channels: green stays above red, blue between
    assert np.all(out[..., 1] >= out[..., 0]) and out.min() == 0.0 and out.max() == 1.0


def test_auto_levels_constant_input_is_finite(ev):
    out = _run(ev, "auto_levels", {}, np.full((64, 64), 0.4, np.float32))
    assert np.isfinite(out).all()


@pytest.mark.parametrize("position", [0.1, 0.3, 0.75])
def test_histogram_scan_covers_position(ev, position):
    x = np.random.default_rng(4).random((128, 128), dtype=np.float32)
    out = _run(ev, "histogram_scan", {"position": position, "contrast": 1.0}, x, 128)
    assert set(np.unique(out)) <= {0.0, 1.0}
    assert abs(float(out.mean()) - position) < 0.01


def test_recipe_points_compile_and_errors():
    reg = get_registry()
    ok = compile_recipe("c = perlin(seed=21).curve([(0, 0), (0.5, 0.8), (1, 1)])\n", "c.pat", registry=reg)
    assert ok.ok, ok.diagnostics
    rec = [n for n in ok.ir["nodes"] if n["type"] == "curve"][0]
    assert rec["params"]["points"] == [[0.0, 0.0], [0.5, 0.8], [1.0, 1.0]]
    cases = {
        "c = perlin().curve([(0, 0), (0, 1)])\n": ("E205", "increase"),
        "c = perlin().curve([(0, 0), (1.5, 1)])\n": ("E205", "outside"),
        "c = perlin().curve([(0, 0)])\n": ("E205", "1 points"),
        "c = perlin().curve(0.5)\n": ("E204", "list of (x, y) points"),
        "c = perlin().curve([(0, 0), 1])\n": ("E204", "pair of numbers"),
    }
    for text, (code, words) in cases.items():
        res = compile_recipe(text, "b.pat", registry=reg)
        assert not res.ok and res.diagnostics[0].code == code and words in res.diagnostics[0].message, \
            (text, [d.to_json() for d in res.diagnostics])


@pytest.mark.parametrize(("lo", "hi"), [(0.4, 0.3), (0.9, 0.1), (3.0, -2.0)])
def test_smoothstep_falls_when_hi_is_below_lo(ev, lo, hi):
    x = np.random.default_rng(5).random((64, 64), dtype=np.float32) * 6 - 3
    down, up = _run(ev, "smoothstep", {"lo": lo, "hi": hi}, x), _run(ev, "smoothstep", {"lo": hi, "hi": lo}, x)
    np.testing.assert_allclose(down, 1 - up, atol=1e-5)
    assert np.all(down[x <= hi] == 1.0) and np.all(down[x >= lo] == 0.0)
    step = _run(ev, "smoothstep", {"lo": 0.4, "hi": 0.4}, x)               # equal: a hard step up, as before
    assert np.array_equal(step >= 0.5, x > 0.4)
