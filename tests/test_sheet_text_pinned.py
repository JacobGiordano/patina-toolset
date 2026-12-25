"""The 512 sheet's readout text, diagnostics and notes, pinned for a few materials: a faster sheet must not change a code, a number or a
word. The text is the same on lavapipe and on a graphics card. The first line (title and device) and the timing lines are left out.

After an intended change of the readout: PATINA_DEVICE=cpu python tests/test_sheet_text_pinned.py writes tests/golden/sheet_text_pinned.json again."""

import argparse
import json
from pathlib import Path

import pytest

from patina import cli
from patina.preview import sheet as SH

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = json.loads((ROOT / "tests" / "golden" / "sheet_text_pinned.json").read_text())

RING = """
seed = 26
wall = surface(albedo="#b0a898", roughness=0.9, height=fbm(freq=4, seed=1))
holes = colonies(size=0.12, levels=2, amount=0.3, seed=2)
noise = fbm(freq=40, octaves=4, seed=3).levels(0.3, 0.7)
ring = (holes.mask.blur(0.012) + 0.45 * (noise - 0.5)).smoothstep(0.1, 0.12)
material(relief=0.006, base=wall, layers=[
    layer("ring", surface(albedo="#d8d2c4", roughness=0.9), mask=ring),
])
"""


def readout(path: str) -> dict:
    a = argparse.Namespace(map=None, output=None, size=512, profile=False, relief=0.02)
    pm, diags, res, doc, ev = cli._preview_of(path, a)
    sr = SH.render_sheet(pm, width=1536, title=path, adapter="", diags=diags, timings={}, profile=False)
    lines = [t for t, _ in sr.lines[1:] if not t.startswith(("Time: ", "Per-node GPU ms"))]
    return {"lines": lines, "diagnostics": [{k: d.get(k) for k in ("code", "message", "hint", "data")}
                                            for d in sr.report["diagnostics"]],
            "notes": sr.report["notes"]}


def _norm(x):
    return json.loads(json.dumps(x, ensure_ascii=False, sort_keys=True))


@pytest.mark.parametrize("recipe", sorted(k for k in GOLDEN if k.endswith(".pat")))
def test_sheet_readout_is_pinned(recipe, monkeypatch):
    monkeypatch.chdir(ROOT)
    assert _norm(readout(recipe)) == GOLDEN[recipe]


def test_w273_readout_is_pinned(tmp_path):
    p = tmp_path / "ring_w273.pat"
    p.write_text(RING)
    got = _norm(readout(str(p)))
    assert got == GOLDEN["ring_w273"]
    assert any(d["code"] == "W273" for d in got["diagnostics"])


if __name__ == "__main__":
    import os
    import tempfile

    os.chdir(ROOT)
    with tempfile.TemporaryDirectory() as d:
        ring = Path(d) / "ring_w273.pat"
        ring.write_text(RING, encoding="utf-8")
        new = {k: _norm(readout(str(ring) if k == "ring_w273" else k)) for k in sorted(GOLDEN)}
    (ROOT / "tests" / "golden" / "sheet_text_pinned.json").write_text(json.dumps(new, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
