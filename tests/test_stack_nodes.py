"""The internal layer-stack nodes (patina/tex/nodes/stack_internal.py).

They are hidden nodes of the global registry: tests/test_node_properties.py runs the generic
property harness on them (fresh-process check included) with the public nodes. This file checks
that recipes, `patina nodes` and `describe` cannot see them, and the exact results of the two
reductions (stack_hnorm, stack_stats), which skip roll and resolution in their declarations.
"""


import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P

REG = get_registry()
INTERNAL = ("stack_decode_normal", "stack_height", "stack_hnorm", "stack_mix", "stack_occlude",
            "stack_stats")


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def test_internal_nodes_are_hidden_not_absent():
    for n in INTERNAL:
        assert REG.lookup(n) is None and n not in REG and n not in REG.names()
        assert n not in [d.name for d in REG]
        d = REG.lookup_internal(n)
        assert d is not None and d.hidden
        assert n in [x.name for x in REG.all_nodes()]
    for n in ("surface", "layer", "below", "material"):
        assert REG.lookup(n) is not None and n in REG.names()
        assert n not in [d.name for d in REG]      # bundles are not iterated as field nodes


def test_harness_covers_internal_nodes():
    ids = dict(P.cases(REG))
    for n in INTERNAL:
        assert any(c == n or c.startswith(n + "[") for c in ids), n
    from tests import test_node_properties as T

    assert {"stack_height", "stack_hnorm", "stack_stats"} <= set(T.NAMES)


def test_recipe_naming_internal_node_is_unknown_name():
    from patina.lang import compile_recipe

    res = compile_recipe("out = stack_occlude(perlin(), perlin())\n", "t.pat", registry=REG)
    assert not res.ok
    assert [d.code for d in res.diagnostics] == ["E201"], res.diagnostics


def test_cli_nodes_and_describe_hide_internal_nodes(capsys):
    from patina.cli import main

    assert main(["nodes"]) == 0
    listing = capsys.readouterr().out
    assert "perlin" in listing and "stack_mix" not in listing
    assert main(["describe", "stack_mix"]) != 0
    r = capsys.readouterr()
    assert "E201" in r.err + r.out and "signature" not in r.out


# ---------------------------------------------------------------- reductions, exactly

@pytest.mark.parametrize("n", [16, 64, 256])
def test_hnorm_range_and_roll(ev, n):
    rng = np.random.default_rng(n)
    h = (rng.random((n, n), dtype=np.float32) * 3.0 - 1.0).astype(np.float32)
    d = REG.lookup_internal("stack_hnorm")
    out = P.run_node(ev, d, {}, {"h": h}, (n, n))
    assert out["range"].shape == (1, 1, 2)
    assert out["range"][0, 0].tolist() == [float(h.min()), float(h.max())]
    want = (h - h.min()) / (h.max() - h.min())
    assert np.abs(out["out"] - want).max() < 1e-6
    rolled = P.run_node(ev, d, {}, {"h": np.roll(h, (3, 5), (0, 1))}, (n, n))
    assert np.array_equal(rolled["range"], out["range"])
    assert np.array_equal(rolled["out"], np.roll(out["out"], (3, 5), (0, 1)))


def test_hnorm_flat_is_zero(ev):
    d = REG.lookup_internal("stack_hnorm")
    out = P.run_node(ev, d, {}, {"h": np.full((32, 32), 0.7, np.float32)}, (32, 32))
    assert out["range"][0, 0].tolist() == [pytest.approx(0.7), pytest.approx(0.7)]
    assert np.all(out["out"] == 0.0)


@pytest.mark.parametrize("n", [16, 128])
def test_stats_sums(ev, n):
    rng = np.random.default_rng(7)
    ins = {k: rng.random((n, n), dtype=np.float32) for k in ("mask", "alpha", "visible")}
    d = REG.lookup_internal("stack_stats")
    s = P.run_node(ev, d, {}, ins, (n, n))["stats"]
    assert s.shape == (1, 1, 4)
    for i, k in enumerate(("mask", "alpha", "visible")):
        assert s[0, 0, i] / (n * n) == pytest.approx(float(ins[k].mean()), abs=1e-5)
    assert s[0, 0, 3] == int(np.count_nonzero(ins["alpha"] > 0.5))     # texels over half


def _doc(nodes, out):
    return {"patina_ir": 1, "kind": "material", "seed": 0, "wrap": True, "nodes": nodes,
            "outputs": {"x": out}, "names": {}}


def _feed(nid):
    return {"id": nid, "type": "__feed__", "version": 1, "params": {}, "inputs": {}}


def test_internal_node_in_user_ir_is_unknown(ev):
    """Only the stack expansion may emit the hidden stack_* nodes."""
    from patina.core.evaluator import EvaluationError

    doc = _doc([_feed("a"), _feed("b"),
                {"id": "o", "type": "stack_occlude", "version": 1, "params": {},
                 "inputs": {"a": "a.out", "b": "b.out"}}], "o.out")
    g = np.full((16, 16), 0.5, np.float32)
    feeds = {"a": {"out": g}, "b": {"out": g}}
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(doc, size=(16, 16), feeds=feeds)
    d = e.value.diagnostics[0]
    assert d["code"] == "E216" and d["node"] == "o" and "unknown node type" in d["message"]
    out = ev.evaluate(doc, size=(16, 16), feeds=feeds, allow_internal=True).fields["x"]
    assert np.allclose(out, 0.25)


@pytest.mark.parametrize("src, consumer", [
    ({"id": "s", "type": "stack_stats", "version": 1, "params": {},
      "inputs": {"mask": "a.out", "alpha": "a.out", "visible": "a.out"}},
     {"id": "c", "type": "blur", "version": None, "params": {}, "inputs": {"x": "s.stats"}}),
    ({"id": "s", "type": "stack_hnorm", "version": 1, "params": {}, "inputs": {"h": "a.out"}},
     {"id": "c", "type": "warp", "version": None, "params": {}, "inputs": {"x": "a.out", "by": "s.range"}}),
])
def test_fixed_size_output_cannot_feed_a_field_input(ev, src, consumer):
    """A 1 x 1 reduction record feeding a full-size input is E204, not garbage."""
    from patina.core.evaluator import EvaluationError

    consumer = dict(consumer, version=REG.lookup(consumer["type"]).version)
    doc = _doc([_feed("a"), src, consumer], "c.out")
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(doc, size=(64, 64), feeds={"a": {"out": np.full((64, 64), 0.5, np.float32)}},
                    allow_internal=True)
    d = e.value.diagnostics[0]
    assert d["code"] == "E204" and d["node"] == "c" and "fixed 1 x 1" in d["message"]
