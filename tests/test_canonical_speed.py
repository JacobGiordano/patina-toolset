"""Sheet speed fix: ir.canonical's fast path gives the same bytes as the plain recursive form."""

import glob
from pathlib import Path

import numpy as np
import pytest

from patina.lang import ir as irmod

ROOT = Path(__file__).resolve().parents[1]


def _plain(value) -> bytes:
    out: list[str] = []
    irmod._canon(value, out)
    return "".join(out).encode("utf-8")


def test_odd_values():
    vals = [None, True, False, 0, -3, 2 ** 70, 0.0, -0.0, 1e-300, 1.5, np.float32(0.1), np.float64(-0.0),
            np.int64(7), "a\"b\\c\n", "ünïcode ✓", ["x", 1, 2.5, [True, None]], ("t", 1),
            {"b": 1, "a": [1.0, {"z": "q", "é": -0.0}]}, {"": {}}, []]
    for v in vals:
        assert irmod.canonical(v) == _plain(v), v
    assert irmod.canonical(vals) == _plain(vals)


def test_nan_and_bad_keys_still_raise():
    for v in (float("nan"), [1.0, float("inf")], {"a": float("-inf")}):
        with pytest.raises(ValueError):
            irmod.canonical(v)
    with pytest.raises(TypeError):
        irmod.canonical({1: 2})


def test_recipe_documents():
    from patina import cli

    paths = sorted(glob.glob(str(ROOT / "presets" / "*.pat")))
    assert paths
    for p in paths:
        doc, h, _ = cli.load(p)
        assert irmod.canonical(irmod.hashable_doc(doc)) == _plain(irmod.hashable_doc(doc)), p
        assert irmod.canonical(doc) == _plain(doc), p
