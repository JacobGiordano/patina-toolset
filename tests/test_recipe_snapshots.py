"""Broken-recipe snapshots and golden IR.

tests/recipes_bad/NAME.pat compiles to the diagnostics in NAME.expected.json (code, span, message,
hint, related). tests/recipes_good/NAME.pat compiles to NAME.ir.json and its hash to NAME.hash.

A recipe's first lines may hold directives:
    # registry: small          compile against a small registry (default: the full fake registry)
    # registry: real        compile against the real registry (patina.core.registry)
    # require-material      compile as for a material export (E209 when there is no material)
    # pad-to-bytes: N       append comment lines until the text is N bytes (size-limit cases)

Regenerate after a deliberate change with PATINA_UPDATE_SNAPSHOTS=1, then review the diff.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from fake_registry import REGISTRY_SMALL, REGISTRY_FULL
from patina.lang import compile_recipe, ir

HERE = Path(__file__).parent
BAD = sorted((HERE / "recipes_bad").glob("*.pat"))
FINE = sorted((HERE / "recipes_now_fine").glob("*.pat"))
GOOD = sorted((HERE / "recipes_good").glob("*.pat"))
UPDATE = os.environ.get("PATINA_UPDATE_SNAPSHOTS") == "1"


def _compile(path: Path):
    text = path.read_text(encoding="utf-8")
    head = text.splitlines()[:3]
    registry = REGISTRY_FULL
    if "# registry: small" in head:
        registry = REGISTRY_SMALL
    elif "# registry: real" in head:
        from patina.core.registry import get_registry

        registry = get_registry()
    for line in head:
        if line.startswith("# pad-to-bytes:"):
            n = int(line.split(":")[1])
            text += "# padding\n" * (-(-(n - len(text.encode("utf-8"))) // 10))
    return compile_recipe(text, path.name, registry=registry, require_material="# require-material" in head)


def _snapshot(diags) -> list[dict]:
    out = []
    for d in diags:
        j = d.to_json()
        out.append({k: j[k] for k in ("code", "span", "message", "hint", "related") if k in j})
    return out


def _check_or_update(path: Path, actual: str):
    if UPDATE or not path.exists():
        if not UPDATE:
            pytest.fail(f"missing snapshot {path.name}; run with PATINA_UPDATE_SNAPSHOTS=1")
        path.write_text(actual, encoding="utf-8")
        return
    assert actual == path.read_text(encoding="utf-8")


def test_corpus_size():
    assert len(BAD) >= 40
    assert len(GOOD) >= 4


@pytest.mark.parametrize("path", BAD, ids=[p.stem for p in BAD])
def test_bad_recipe(path: Path):
    res = _compile(path)
    assert not res.ok, "a broken recipe compiled"
    assert res.ir is None
    from patina.core.diagnostics import sort_diagnostics

    snap = _snapshot(sort_diagnostics(res.diagnostics))
    # the file name says which code the recipe is about
    want = path.stem.split("_")[0].upper()
    assert want in {d["code"] for d in snap}, f"expected a {want} diagnostic"
    for d in snap:
        assert d["message"] and not d["message"].endswith(".")
        assert len(d["span"]) == 4 if "span" in d else True
    _check_or_update(path.with_suffix(".expected.json"), json.dumps(snap, indent=2, ensure_ascii=False) + "\n")


@pytest.mark.parametrize("path", FINE, ids=[p.stem for p in FINE])
def test_recipes_that_used_to_be_refused(path: Path):
    """Loops, if, lists, comparisons, colour for grey, numbers out of range: all of it once stopped a recipe."""
    from patina.core.registry import get_registry

    res = compile_recipe(path.read_text(encoding="utf-8"), path.name, registry=get_registry())
    assert res.ok, "\n".join(f"{d.code} {d.message}" for d in res.diagnostics)
    want = path.stem in ("e205_constant_mask", "e205_out_of_range", "e206_non_integer_frequency")
    assert ("W205" in {d.code for d in res.diagnostics}) == want


@pytest.mark.parametrize("path", GOOD, ids=[p.stem for p in GOOD])
def test_good_recipe_golden_ir(path: Path):
    res = _compile(path)
    assert res.ok, "\n".join(f"{d.code} {d.message}" for d in res.diagnostics)
    assert ir.validate_structure(res.ir) == []
    doc = dict(res.ir)
    doc.pop("source")  # holds the file hash; covered by the hash file instead
    _check_or_update(path.with_suffix(".ir.json"), ir.dumps_pretty(doc) + "\n")
    _check_or_update(path.with_suffix(".hash"), res.ir_hash + "\n")
    # compiling twice gives the same bytes
    assert ir.canonical(_compile(path).ir) == ir.canonical(res.ir)
