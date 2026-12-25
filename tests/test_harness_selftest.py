"""The harness must fail on broken nodes .

The broken nodes live only in a test registry built here, never in the real one.
Each case asserts that the matching check raises PropertyFailure, and a wrapped
control node shows the same check passes when the node is right.
"""

from pathlib import Path

import numpy as np
import pytest

from patina.core.evaluator import EvaluationError, Evaluator
from patina.core.registry import Float, Gray, Int, Registry, Seed, get_registry
from patina.testing import properties as P

WGSL = Path(__file__).resolve().parent / "selftest_wgsl"


class BrokenFloat(Float):
    """A parameter type whose WGSL member and packing disagree with its promise:
    it says Float (f32) but travels as i32 holding value * 1000."""

    wgsl = "i32"

    def pack_value(self, value, ctx):
        return int(round(float(value) * 1000))


@pytest.fixture(scope="module")
def reg():
    r = Registry("selftest")
    box = dict(category="filter", inputs={"x": Gray}, outputs={"out": Gray},
               params={"radius": Int(1, 8, default=3)})
    r.node("bad_blur_clamp", wgsl=str(WGSL / "bad_blur_clamp.wgsl"), **box)(lambda *a: None)
    box = dict(box, params={"radius": Int(1, 8, default=3)})
    r.node("good_box_blur", wgsl=str(WGSL / "good_box_blur.wgsl"), **box)(lambda *a: None)
    # wraps correctly, but the radius is in texels: must fail the resolution check
    r.node("bad_texel_blur", wgsl=str(WGSL / "good_box_blur.wgsl"), res_stable=True, **box)(lambda *a: None)
    # wraps x but clamps the optional mask: must fail roll once the mask is bound
    r.node("bad_optional_clamp", category="filter", inputs={"x": Gray}, optional_inputs={"mask": Gray},
           outputs={"out": Gray}, wgsl=str(WGSL / "bad_optional_clamp.wgsl"))(lambda *a: None)
    # makes NaN from finite inputs: the evaluator must trace E501 to it, not to its consumer
    r.node("bad_nan", category="filter", inputs={"x": Gray}, outputs={"out": Gray},
           wgsl=str(WGSL / "bad_nan.wgsl"))(lambda *a: None)
    r.node("bad_layout", category="math", outputs={"out": Gray}, wgsl=str(WGSL / "bad_layout.wgsl"),
           params={"gain": BrokenFloat(0.0, 1.0, default=0.25),
                   "offset": Float(0.0, 1.0, default=0.5)})(lambda *a: None)
    r.node("bad_struct", category="math", outputs={"out": Gray},
           wgsl=str(WGSL / "bad_struct.wgsl"), params={"gain": Float(0, 1)})(lambda *a: None)
    r.node("bad_noise_nowrap", category="noise", outputs={"out": Gray},
           wgsl=str(WGSL / "bad_noise_nowrap.wgsl"),
           params={"freq": Int(1, 64, default=8), "seed": Seed()})(lambda *a: None)
    return r


@pytest.fixture(scope="module")
def ev(gpu_device, reg):
    return Evaluator(gpu_device, registry=reg)


def test_test_nodes_stay_out_of_the_real_registry(reg):
    for n in reg.names():
        assert get_registry().lookup(n) is None


def test_non_wrapping_blur_fails_roll(reg, ev):
    with pytest.raises(P.PropertyFailure, match=r"\[bad_blur_clamp\] roll"):
        P.check_roll(reg.lookup("bad_blur_clamp"), ev)
    P.check_roll(reg.lookup("good_box_blur"), ev)  # control: the wrapped version passes


def test_misdeclared_uniform_layout_fails_param_echo(reg, gpu_device):
    with pytest.raises(P.PropertyFailure, match=r"\[bad_layout\] param_echo"):
        P.check_param_echo(reg.lookup("bad_layout"), gpu_device)
    P.check_param_echo(reg.lookup("good_box_blur"), gpu_device)  # control


def test_hand_written_params_struct_fails_lint_and_compile(reg, ev):
    d = reg.lookup("bad_struct")
    with pytest.raises(P.PropertyFailure, match=r"\[bad_struct\] lint"):
        P.check_lint(d)
    # and the duplicate struct does not compile either (E502, not a crash)
    with pytest.raises(EvaluationError) as e:
        P.run_node(ev, d, d.full_params({}), {}, (32, 32))
    assert e.value.diagnostics[0]["code"] == "E502"


def test_non_wrapping_generator_fails_seam(reg, ev):
    with pytest.raises(P.PropertyFailure, match=r"\[bad_noise_nowrap\] seam"):
        P.check_seam(reg.lookup("bad_noise_nowrap"), ev)
    P.check_seam(get_registry().lookup("perlin"), Evaluator(ev.device))  # control


def test_lint_catches_every_forbidden_form():
    for text in ("struct Params { a: f32 };", "struct Ctx { a: f32 };",
                 "@group(0) @binding(5) var t: texture_2d<f32>;",
                 "fn lowbias32(v: u32) -> u32 { return v; }"):
        assert P.lint_wgsl(text), text
    assert not P.lint_wgsl("fn helper(p: vec2<i32>) -> f32 { return 0.0; }")


def test_texel_radius_blur_fails_resolution(reg, ev):
    with pytest.raises(P.PropertyFailure, match=r"\[bad_texel_blur\] resolution"):
        P.check_resolution(reg.lookup("bad_texel_blur"), ev)
    real = Evaluator(ev.device)
    for name in ("perlin", "levels", "blur"):  # controls: tile-relative nodes pass
        P.check_resolution(get_registry().lookup(name), real)


def test_roll_binds_optional_inputs(reg, ev):
    with pytest.raises(P.PropertyFailure, match=r"\[bad_optional_clamp\] roll"):
        P.check_roll(reg.lookup("bad_optional_clamp"), ev)


def test_determinism_prefix_runs(gpu_device):
    real = Evaluator(gpu_device)
    d = get_registry().lookup("levels")
    prefix = P._unrelated_prefix(real, d)
    assert prefix
    ins = P.make_inputs(d, (32, 32), np.random.default_rng(0))
    out = P.run_node(real, d, d.full_params({}), ins, (32, 32), prefix=prefix)
    assert sorted(k for k in out if k.startswith(P.PREFIX_OUTPUT)) == \
        sorted(P.PREFIX_OUTPUT + n["id"] for n in prefix)
    P.check_determinism(d, real)


def test_nan_from_finite_inputs_is_traced_to_the_node(reg, ev):
    feed = np.full((64, 64), 0.5, np.float32)
    nodes = [{"id": "n0", "type": "__feed__", "version": 1, "params": {}, "inputs": {}},
             {"id": "n1", "type": "good_box_blur", "version": 1, "params": {}, "inputs": {"x": "n0.out"}},
             {"id": "n2", "type": "bad_nan", "version": 1, "params": {}, "inputs": {"x": "n1.out"}},
             {"id": "n3", "type": "good_box_blur", "version": 1, "params": {}, "inputs": {"x": "n2.out"}}]
    doc = {"patina_ir": 1, "kind": "material", "seed": 1, "wrap": True, "nodes": nodes,
           "outputs": {"o": "n3.out"}}
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(doc, size=(64, 64), feeds={"n0": {"out": feed}})
    d = e.value.diagnostics[0]
    assert d["code"] == "E501" and d["node"] == "n2" and "bad_nan" in d["message"]
    with pytest.raises(P.PropertyFailure, match=r"\[bad_nan\] ranges: out: NaN|\[bad_nan\] ranges: NaN"):
        P.check_ranges(reg.lookup("bad_nan"), ev, samples=1)


def test_relative_reference_tolerance_is_opt_in():
    """The relative part of the reference tolerance (TestSpec.reference_rtol) stays 0 by default and is
    used only by nodes that divide into large outputs, at 4 ulp of fp32 (docs/CONTRIBUTING-NODES.md 7.3)."""
    from patina.core.registry import FP32_EPS, TestSpec

    assert TestSpec().reference_rtol == 0.0
    users = {d.name: d.tests.reference_rtol for d in get_registry() if d.tests.reference_rtol}
    assert users == {"div": 4 * FP32_EPS, "remap": 4 * FP32_EPS}
