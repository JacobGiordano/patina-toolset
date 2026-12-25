"""Unit tests for the recipe language: canonical form, hashing, spans, compiler details."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from fake_registry import REGISTRY_SMALL, REGISTRY_FULL
from patina.core import diagnostics as D
from patina.lang import compile_recipe, ir
from patina.lang.parser import parse

# --------------------------------------------------------------------------- canonical form (internals 1.4)

FIXED = {
    "patina_ir": 1, "kind": "material", "seed": 42, "wrap": True,
    "nodes": [
        {"id": "n0", "type": "perlin", "version": 1, "params": {"freq": 8, "seed": 1}, "inputs": {},
         "src": [1, 1, 1, 20]},
        {"id": "n1", "type": "levels", "version": 1,
         "params": {"in_lo": 0.35, "in_hi": 0.65, "gamma": 1.0, "out_lo": -0.0, "out_hi": 1.0},
         "inputs": {"x": "n0.out"}, "src": [2, 1, 2, 30]},
        {"id": "n2", "type": "const_color", "version": 1, "params": {"value": [1e-05, 0.5, 2.0]}, "inputs": {},
         "src": [3, 1, 3, 9]},
    ],
    "outputs": {}, "names": {"crisp": "n1.out", "grün": "n0.out"},
    "source": {"path": "x.pat", "sha256": "0"},
}
FIXED_HASH = "291d56ff780e626ebdd22708362376873750f8365da8d4851248181f637a3e2f"


def test_pinned_ir_hash():
    assert ir.ir_hash(FIXED) == FIXED_HASH


def test_canonical_rules():
    assert ir.canonical({"b": 1, "a": [2.0, 0.1, 1e-05, -0.0, True, None]}) == \
        b'{"a":[2.0,0.1,1e-05,0.0,true,null],"b":1}'
    assert ir.canonical("grün") == '"grün"'.encode()
    assert ir.canonical({"é": 1, "z": 2, "Z": 3}) == '{"Z":3,"z":2,"é":1}'.encode()
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            ir.canonical([bad])


def test_hash_ignores_source_names_and_spans():
    d = copy.deepcopy(FIXED)
    d["names"] = {}
    d["source"] = {"path": "elsewhere.pat", "sha256": "1"}
    for n in d["nodes"]:
        n["src"] = [9, 9, 9, 9]
        n["via"] = [1, 2, 3, 4]
    assert ir.ir_hash(d) == FIXED_HASH
    d["seed"] = 43
    assert ir.ir_hash(d) != FIXED_HASH


def test_node_keys_ignore_ids():
    keys = ir.node_keys(FIXED)
    d = copy.deepcopy(FIXED)
    # put the const node first and renumber
    n0, n1, n2 = d["nodes"]
    n2["id"], n0["id"], n1["id"] = "n0", "n1", "n2"
    n1["inputs"] = {"x": "n1.out"}
    d["nodes"] = [n2, n0, n1]
    keys2 = ir.node_keys(d)
    assert keys["n1"] == keys2["n2"] and keys["n0"] == keys2["n1"] and keys["n2"] == keys2["n0"]


def test_validate_structure():
    assert ir.validate_structure(FIXED) == []
    d = copy.deepcopy(FIXED)
    d["nodes"][1]["inputs"] = {"x": "n5.out"}
    d["nodes"][0]["id"] = "n7"
    errs = ir.validate_structure(d)
    assert any("dense" in e for e in errs) and any("does not come earlier" in e for e in errs)


def test_hex_to_linear_matches_registry():
    from patina.core.registry import hex_to_linear as reg_hex

    for h in ("#000000", "#ffffff", "#8f9296", "#2f5d3a", "#0a0b0c"):
        assert ir.hex_to_linear(h) == list(reg_hex(h))
    assert ir.hex_to_linear("#abc") == ir.hex_to_linear("#aabbcc")


# --------------------------------------------------------------------------- spans


def test_columns_are_code_points():
    text = 'größe = perlin(freq=8)\nx = größe.levels(low=0.2)\n'
    res = compile_recipe(text, "u.pat", registry=REGISTRY_SMALL)
    (d,) = res.diagnostics
    assert d.code == "E202"
    # 'x = größe.levels(' is 17 code points (but 19 UTF-8 bytes); 'low' starts at column 18
    assert d.span == (2, 18, 2, 21)


def test_parse_collects_all_whitelist_errors():
    p = parse("import os\nfor i in x:\n    pass\ny = a if b else c\nz = [q for q in r]\n", "m.pat")
    assert [d.code for d in p.diagnostics] == ["E101"] * 4


# --------------------------------------------------------------------------- compiler details


def _ok(text, registry=REGISTRY_FULL):
    res = compile_recipe(text, "t.pat", registry=registry)
    assert res.ok, D.format_text(res.diagnostics)
    return res.ir


def test_floats_are_floats_and_ints_ints():
    doc = _ok("x = perlin(freq=8.0).levels(0, 1)\n")
    perlin, levels = doc["nodes"]
    assert perlin["params"]["freq"] == 8 and isinstance(perlin["params"]["freq"], int)
    assert isinstance(levels["params"]["in_lo"], float) and isinstance(levels["params"]["in_hi"], float)
    assert b'"in_hi":1.0' in ir.canonical(doc)


def test_hex_constant_becomes_linear_const_color():
    doc = _ok('m = mix("#ffffff", "#000000", perlin())\n')
    c = doc["nodes"][0]
    assert c["type"] == "const_color" and c["params"]["value"] == [1.0, 1.0, 1.0]
    assert "src" in c


def test_seed_and_names():
    doc = _ok("seed = 9\nt = tiles()\nh = t.height\nn = perlin()\nk = 3\n")
    assert doc["seed"] == 9
    assert doc["names"] == {"t": "n0", "h": "n0.height", "n": "n1.out"}


def test_comments_spacing_and_names_do_not_change_the_hash():
    a = compile_recipe("n = perlin(freq=8)\nm = n.levels(0.2, 0.8)\n", "a.pat", registry=REGISTRY_SMALL)
    b = compile_recipe("# other\nfoo   =  perlin( freq = 8 )   # noise\n\nbar = levels(foo, in_lo=0.2, in_hi=0.8)\n",
                       "b.pat", registry=REGISTRY_SMALL)
    assert a.ok and b.ok and a.ir_hash == b.ir_hash


def test_macro_nodes_carry_via():
    doc = _ok("def c(x):\n    return x.levels(0.1, 0.9)\n\ny = c(perlin())\n")
    lv = doc["nodes"][1]
    assert lv["type"] == "levels" and lv["src"] == [4, 5, 4, 16] and lv["via"] == [2, 12, 2, 30]


def test_below_lowered_once_per_layer():
    text = (
        's = surface(height=perlin())\n'
        'p = surface(albedo="#ff0000")\n'
        'worn = below.height.levels(0.4, 0.6)\n'
        'material(base=s, layers=[layer("a", p, mask=worn), layer("b", p, mask=worn * mask_of("a"))])\n'
    )
    doc = _ok(text)
    belows = [n for n in doc["nodes"] if n["type"] == "below"]
    layers = [n for n in doc["nodes"] if n["type"] == "layer"]
    assert len(belows) == 2 and len(layers) == 2
    assert belows[0]["inputs"]["stack"] == "n1.out"  # the base surface
    assert belows[1]["inputs"]["stack"] == f"{layers[0]['id']}.stack"
    mul = [n for n in doc["nodes"] if n["type"] == "mul"][0]
    assert mul["inputs"]["b"] == f"{layers[0]['id']}.mask"
    assert "worn" not in doc["names"]  # depends on the layer; no single node
    assert set(doc["outputs"]) >= {"albedo", "roughness", "height", "normal"}


def test_real_registry_accepts_compiled_params():
    """Every node the compiler emits for the real exemplars passes the registry's own check."""
    from patina.core.registry import get_registry

    reg = get_registry()
    text = Path(__file__).parent.joinpath("recipes_good", "exemplar.pat").read_text()
    res = compile_recipe(text, "exemplar.pat", registry=reg)
    assert res.ok, D.format_text(res.diagnostics)
    for n in res.ir["nodes"]:
        decl = reg.lookup(n["type"])
        assert decl.version == n["version"]
        full = decl.full_params(n["params"])
        assert set(full) == set(n["params"])


def test_arithmetic_unavailable_reports_unavailable_once_per_node():
    res = compile_recipe("n = perlin()\na = n * 0.5\nb = n * 0.25\n", "t.pat", registry=REGISTRY_SMALL)
    codes = [(d.code, d.message) for d in res.diagnostics]
    assert codes == [("E212", "mul() is not available yet (2 uses)")]


# --------------------------------------------------------------------------- diagnostics


def test_json_shape_matches_contract():
    res = compile_recipe("x = perlin().levels(low=0.2)\n", "painted_metal.pat", registry=REGISTRY_SMALL)
    out = D.to_json(res.diagnostics)
    assert set(out) == {"ok", "diagnostics"} and out["ok"] is False
    (d,) = out["diagnostics"]
    assert d == {
        "code": "E202", "severity": "error", "message": "levels(): unknown parameter 'low'",
        "hint": "did you mean 'in_lo'? signature: levels(x, in_lo=0, in_hi=1, gamma=1, out_lo=0, out_hi=1)",
        "file": "painted_metal.pat", "span": [1, 21, 1, 24],
        "data": {"param": "low", "suggestions": ["in_lo", "out_lo"]},
    }
    text = D.format_text(res.diagnostics)
    assert text.splitlines()[0] == "E202 painted_metal.pat:1:21  levels(): unknown parameter 'low'"
    assert text.splitlines()[1].startswith("     did you mean 'in_lo'?")


def test_sorting_puts_spanless_last():
    ds = [D.Diagnostic("W210", "late"), D.Diagnostic("E205", "b", file="a", span=(2, 1, 2, 2)),
          D.Diagnostic("E201", "a", file="a", span=(1, 5, 1, 6))]
    assert [d.message for d in D.sort_diagnostics(ds)] == ["a", "b", "late"]


def test_every_used_code_is_documented():
    import re

    root = Path(__file__).parent.parent
    used = set()
    for p in list((root / "patina" / "lang").glob("*.py")) + [root / "patina" / "cli.py"]:
        used |= set(re.findall(r'"([EW][0-9]{3})"', p.read_text()))
    assert used <= set(D.CODES), sorted(used - set(D.CODES))


def test_retired_codes_stay_retired():
    import re

    assert not set(D.RETIRED) & set(D.CODES)
    root = Path(__file__).parent.parent
    for p in (root / "patina").rglob("*.py"):
        if p.name == "diagnostics.py":
            continue
        used = set(re.findall(r"[EW][0-9]{3}", p.read_text()))
        assert not used & set(D.RETIRED), (p, used & set(D.RETIRED))


def test_docs_page_in_sync():
    page = Path(__file__).parent.parent / "docs" / "diagnostics.md"
    assert page.read_text(encoding="utf-8") == D.docs_markdown(), \
        "regenerate: .venv/bin/python -m patina.core.diagnostics > docs/diagnostics.md"


def test_snapshot_files_are_json():
    for p in (Path(__file__).parent / "recipes_bad").glob("*.expected.json"):
        json.loads(p.read_text())


def test_language_doc_examples_compile():
    """The first example of docs/language.md compiles against the real registry; the def example too."""
    import re

    from patina.core.registry import get_registry

    page = (Path(__file__).parent.parent / "docs" / "language.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", page, re.S)
    first, crisp = blocks[0], blocks[1]
    assert compile_recipe(first, "grain.pat", registry=get_registry()).ok
    res = compile_recipe(crisp, "crisp.pat", registry=REGISTRY_FULL)
    assert res.ok, D.format_text(res.diagnostics)
    # the material example parses and checks, and reports only "not available yet" and unknown nodes
    res = compile_recipe(blocks[2], "m.pat", registry=REGISTRY_SMALL)
    assert {d.code for d in res.diagnostics} <= {"E201", "E212"}


def test_assigned_material_channels():
    doc = _ok('s = surface(albedo="#808080")\nm = material(base=s)\nr = m.albedo.grayscale()\nperlin()\n')
    types = [n["type"] for n in doc["nodes"]]
    assert types.count("material") == 1
    mid = doc["names"]["m"]
    assert doc["outputs"]["albedo"] == f"{mid}.albedo"
    gs = [n for n in doc["nodes"] if n["type"] == "grayscale"][0]
    assert gs["inputs"]["x"] == f"{mid}.albedo"
    assert types[-1] == "perlin"  # a bare call statement compiles (dead)


# --------------------------------------------------------------------------- compile budgets (review F1-F3)

BUDGET_CASES = ["e100_deep_expression", "e205_huge_literal", "e205_constant_out_of_range",
                "e210_folded_integer_growth", "e217_exponential_def", "e217_exponential_empty_def",
                "e217_too_many_nodes", "e217_oversize_source"]


@pytest.mark.parametrize("name", BUDGET_CASES)
def test_hostile_recipes_fail_fast(name):
    import time

    from test_recipe_snapshots import _compile

    # CPU time of this process: wall time depends on what else the machine runs
    t = time.process_time()
    res = _compile(Path(__file__).parent / "recipes_bad" / f"{name}.pat")
    assert time.process_time() - t < 1.0
    assert not res.ok and res.ir is None


def test_long_sum_compiles():
    # 500 terms raised RecursionError in the lowerer before
    res = compile_recipe("p = perlin()\nx = " + "+".join(["p"] * 500) + "\n", registry=REGISTRY_FULL)
    assert res.ok, res.diagnostics
    assert len(res.ir["nodes"]) == 500


def test_long_node_chain_compiles():
    lines = ["def f0(x):", "    a = x.levels(0.1, 0.9)"] + ["    a = a.levels(0.1, 0.9)"] * 48 + \
        ["    return a", ""]
    for i in range(1, 7):
        lines += [f"def f{i}(x):", f"    return f{i - 1}(f{i - 1}(x))", ""]
    res = compile_recipe("\n".join(lines) + "\ny = f6(perlin())\n", registry=REGISTRY_FULL)
    assert res.ok, res.diagnostics
    assert len(res.ir["nodes"]) == 1 + 64 * 49


def test_folded_integers_stay_bounded():
    res = compile_recipe("a = 9007199254740992 * 4\nx = perlin().levels(a / a / 2)\n", registry=REGISTRY_FULL)
    assert res.ok, res.diagnostics


def test_compile_raises_nothing_for_overflow(monkeypatch):
    from patina.lang import interp

    def boom(self):
        raise OverflowError("x")

    monkeypatch.setattr(interp.Lowerer, "run", boom)
    res = compile_recipe("x = perlin()\n", registry=REGISTRY_FULL)
    assert [d.code for d in res.diagnostics] == ["E205"]
    monkeypatch.setattr(interp.Lowerer, "run", lambda self: (_ for _ in ()).throw(MemoryError()))
    assert [d.code for d in compile_recipe("x = perlin()\n", registry=REGISTRY_FULL).diagnostics] == ["E217"]


def test_same_seeded_generator_twice_warns_w270():
    res = compile_recipe("a = perlin(freq=8)\nb = perlin(freq=8)\nc = perlin(freq=8, seed=2)\nd = levels(a)\n",
                         "w.pat", registry=REGISTRY_FULL)
    assert res.ok
    w = [d for d in res.diagnostics if d.code == "W270"]
    assert len(w) == 1 and w[0].span[0] == 2 and w[0].related[0].span[0] == 1
    # reusing one name, or different seeds, does not warn
    res = compile_recipe("a = perlin(freq=8)\nb = a.levels(0.2, 0.8)\nc = a.blur(0.01)\n", registry=REGISTRY_FULL)
    assert not [d for d in res.diagnostics if d.code == "W270"]
