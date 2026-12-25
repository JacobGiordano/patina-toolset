"""Polymorphic field types (internals 2.5): GrayOrColor inputs, Like("x") outputs.

The generic property checks run every tested resolution (tests/test_node_properties.py);
this file covers what they cannot see: Gray results bit-identical to the Gray-only nodes, the
evaluator's specialisation and type errors, the compiler's Like resolution, and the
declaration rules.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from golden_device import need_the_recorded_renderer

from patina.core import registry as R
from patina.core.evaluator import Evaluator, EvaluationError
from patina.core.registry import Color, Gray, GrayOrColor, Like, RegistryError, get_registry
from patina.lang import compile_recipe
from patina.testing import properties as P

# sha256 of the Gray outputs rendered by the first, Gray-only levels and blur on lavapipe,
# recorded before they became polymorphic: the Gray specialisation must not change a bit.
PINNED = [
    ("levels", {"in_lo": 0.1, "in_hi": 0.8, "gamma": 1.7, "out_lo": 0.05, "out_hi": 0.9},
     "844ea0624156eb6317317951321681aa4e307a0ecd60bd09baea21cd93dc8cb2"),
    ("levels", {}, "0a3c0eff15da15ffa8032e63fa8ff6527a2c067ac59c0354a2d9d2bda883bd4d"),
    ("blur", {"sigma": 0.02}, "ed57c02c09b547a26fc6eed8b4470b6192b9268c879ca235799fea95d5cdc09f"),
    ("blur", {"sigma": 0.1}, "0ecbd604c31388ddebc3a21402bc291691fbbd1a91b24d331f39ea83d320e039"),
]


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


@pytest.mark.parametrize("name,params,digest", PINNED, ids=[f"{n}-{i}" for i, (n, _, _) in enumerate(PINNED)])
def test_gray_values_are_as_they_were(ev, name, params, digest):
    need_the_recorded_renderer(ev.adapter)
    x = np.random.default_rng(5).random((128, 128), dtype=np.float32)
    d = get_registry().lookup(name)
    out = P.run_node(ev, d, d.full_params(params), {"x": x}, (128, 128))["out"]
    assert hashlib.sha256(out.tobytes()).hexdigest() == digest


@pytest.mark.parametrize("name,params", [("levels", {"gamma": 2.0, "in_lo": 0.2}), ("blur", {"sigma": 0.1}),
                                         ("blur", {"sigma": 0.02})])
def test_color_channels_match_gray(ev, name, params):
    """Each channel of a Color result equals the Gray result of that channel."""
    rng = np.random.default_rng(9)
    c = rng.random((64, 64, 4), dtype=np.float32)
    c[..., 3] = 1.0
    d = get_registry().lookup(name)
    fp = d.full_params(params)
    col = P.run_node(ev, d, fp, {"x": c}, (64, 64))["out"]
    assert col.shape == (64, 64, 4) and np.all(col[..., 3] == 1.0)
    for ch in range(3):
        g = P.run_node(ev, d, fp, {"x": np.ascontiguousarray(c[..., ch])}, (64, 64))["out"]
        np.testing.assert_allclose(col[..., ch], g, atol=1e-6)


def test_evaluator_refuses_wrong_input_type(ev):
    ids = np.ones((64, 64), np.uint32)
    doc = {"patina_ir": 1, "kind": "material", "seed": 0, "wrap": True, "outputs": {"o": "n1.out"},
           "nodes": [{"id": "n0", "type": "__feed__", "version": 1, "params": {}, "inputs": {}},
                     {"id": "n1", "type": "levels", "version": 1, "params": {}, "inputs": {"x": "n0.out"}}]}
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(doc, size=(64, 64), feeds={"n0": {"out": ids}})
    d = e.value.diagnostics[0]
    assert d["code"] == "E204" and "Gray or Color" in d["message"] and d["node"] == "n1"


def test_chain_of_polymorphic_nodes_keeps_color(ev):
    """const_color -> blur -> levels: every node specialises to Color."""
    doc = {"patina_ir": 1, "kind": "material", "seed": 0, "wrap": True, "outputs": {"o": "n2.out"},
           "nodes": [{"id": "n0", "type": "const_color", "version": 1, "params": {"value": [0.2, 0.5, 0.8]},
                      "inputs": {}},
                     {"id": "n1", "type": "blur", "version": 1, "params": {"sigma": 0.05},
                      "inputs": {"x": "n0.out"}},
                     {"id": "n2", "type": "levels", "version": 1, "params": {"gamma": 1.0},
                      "inputs": {"x": "n1.out"}}]}
    out = ev.evaluate(doc, size=(64, 64)).fields["o"]
    assert out.shape == (64, 64, 4)
    np.testing.assert_allclose(out[0, 0], [0.2, 0.5, 0.8, 1.0], atol=1e-5)


def test_specialise_and_resolutions():
    d = get_registry().lookup("levels")
    assert d.polymorphic and d.poly_inputs() == ["x"]
    assert [t["x"] for t in d.resolutions()] == ["Gray", "Color"]
    assert d.specialise({"x": Color}) is d.specialise({"x": "Color"})
    with pytest.raises(RegistryError, match="Gray or Color"):
        d.specialise({"x": "Vec2"})
    with pytest.raises(RegistryError, match="polymorphic"):
        d.kernel().source()
    src = d.specialise({"x": Color}).kernel().source()
    assert "rgba32float, write" in src and "fn fetch_x" in src and "fn store_out" in src
    assert "const x_channels: u32 = 3u;" in src
    gsrc = d.specialise({"x": Gray}).kernel().source()
    assert "r32float, write" in gsrc and "const x_channels: u32 = 1u;" in gsrc


def test_like_widening():
    assert R.widest([Gray, Color]) == "Color"
    assert R.widest([Gray, Gray]) == "Gray"
    assert R.widest(["Vec2", Gray]) == "Vec2"
    with pytest.raises(RegistryError, match="cannot combine"):
        R.widest([Color, "Vec2"])
    assert Like("a", "b").resolve({"a": Gray, "b": Color}) == "Color"


def test_declaration_rules():
    with pytest.raises(RegistryError, match="not inputs"):
        R.make_decl("x", category="tone", inputs={"x": GrayOrColor}, outputs={"out": Like("y")}, wgsl="x")
    with pytest.raises(RegistryError, match="union"):
        R.make_decl("x", category="tone", inputs={"x": GrayOrColor}, outputs={"out": GrayOrColor}, wgsl="x")
    with pytest.raises(RegistryError, match="only an output"):
        R.make_decl("x", category="tone", inputs={"x": Like("x")}, outputs={"out": Gray}, wgsl="x")


def test_compiler_resolves_like_outputs():
    reg = get_registry()
    ok = compile_recipe('c = levels("#336699", gamma=2)\nb = c.blur(0.02)\n', "t.pat", registry=reg)
    assert ok.ok, ok.diagnostics
    types = [n["type"] for n in ok.ir["nodes"]]
    assert types == ["const_color", "levels", "blur"]


def test_compiler_like_type_checks_downstream():
    from fake_registry import FakeRegistry, _base, _decl

    ds = _base() + [_decl("gray_only", "tone", inputs={"x": "Gray"})]
    for d in ds:
        if d.name in ("levels", "blur"):
            d.inputs = {"x": GrayOrColor}
            d.outputs = {"out": Like("x")}
    reg = FakeRegistry(ds)
    good = compile_recipe("g = perlin().levels(0.2, 0.8).gray_only()\n", "g.pat", registry=reg)
    assert good.ok, good.diagnostics
    bad = compile_recipe('g = levels("#336699").gray_only()\n', "b.pat", registry=reg)
    assert not bad.ok
    d = bad.diagnostics[0]
    assert d.code == "E204" and "expects Gray but got Color" in d.message
    bad2 = compile_recipe("g = levels(perlin().blur(0.01), gamma=12)\n", "b2.pat", registry=reg)
    assert [x.code for x in bad2.diagnostics] == ["W205"]
