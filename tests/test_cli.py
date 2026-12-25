"""The patina CLI: exit codes, output shapes, and the end-to-end render on the session's adapter."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from patina.cli import main

HERE = Path(__file__).parent
EXEMPLAR = HERE / "recipes_good" / "exemplar.pat"


@pytest.fixture(autouse=True)
def _device(monkeypatch, gpu_spec):
    # Keep the session's device. Forcing "cpu" here would set the lavapipe-only driver filter for the
    # whole worker process if this test opened the device first, and a GPU run would then find no GPU.
    monkeypatch.setenv("PATINA_DEVICE", gpu_spec)


def _write(tmp_path: Path, text: str, name="r.pat") -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_check_ok(capsys):
    assert main(["check", str(EXEMPLAR)]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"ok: {EXEMPLAR} (")


def test_check_json_ok(capsys):
    assert main(["check", str(EXEMPLAR), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and len(out["ir_hash"]) == 64 and out["diagnostics"] == []


def test_check_errors_text_and_json(tmp_path, capsys):
    p = _write(tmp_path, "x = perlin().levels(low=0.2)\nclass Y:\n    pass\n")
    assert main(["check", str(p)]) == 1
    out = capsys.readouterr().out
    assert "Traceback" not in out
    assert out.splitlines()[0] == f"E101 {p}:2:1  classes are not allowed in recipes"
    assert main(["check", str(p), "--json"]) == 1
    j = json.loads(capsys.readouterr().out)
    assert j["ok"] is False and "ir_hash" not in j
    assert [d["code"] for d in j["diagnostics"]] == ["E101"]  # later stages wait for the syntax stage


def test_check_json_contract_fields(tmp_path, capsys):
    p = _write(tmp_path, "def w(x):\n    return x.levels(0, 1, mode=20.0)\n\ny = w(perlin())\n")
    assert main(["check", str(p), "--json"]) == 1
    (d,) = json.loads(capsys.readouterr().out)["diagnostics"]
    assert d["code"] == "E202" and d["severity"] == "error"
    assert d["span"] == [4, 5, 4, 16] and d["file"] == str(p)
    assert d["related"] == [{"file": str(p), "span": [2, 27, 2, 31], "message": "inside def 'w'"}]
    assert set(d) <= {"code", "severity", "message", "hint", "file", "span", "node", "related", "data"}


def test_compile_prints_ir(capsys):
    assert main(["compile", str(EXEMPLAR)]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["patina_ir"] == 1 and [n["type"] for n in doc["nodes"]][:3] == ["perlin", "levels", "blur"]
    assert main(["compile", str(EXEMPLAR), "--canonical"]) == 0
    from patina.lang import ir

    assert capsys.readouterr().out.strip().encode() == ir.canonical(doc)


def test_ir_file_roundtrip(tmp_path, capsys):
    assert main(["compile", str(EXEMPLAR)]) == 0
    p = _write(tmp_path, capsys.readouterr().out, "ex.json")
    assert main(["check", str(p), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    bad = _write(tmp_path, '{"patina_ir": 1, "nodes": 3}', "bad.json")
    assert main(["check", str(bad)]) == 1
    assert "E100" in capsys.readouterr().out


def test_missing_file(capsys):
    assert main(["check", "/nonexistent/x.pat"]) == 1
    assert "E601" in capsys.readouterr().out


def test_render_end_to_end(tmp_path, capsys, gpu_spec, gpu_adapter):
    """A recipe using perlin, levels and blur renders from the CLI, and the CLI
    names the adapter the session uses (lavapipe for PATINA_DEVICE=cpu, the GPU for gpu)."""
    out = tmp_path / "soft.png"
    assert main(["render", str(EXEMPLAR), "--size", "512", "--output", "soft", "-o", str(out), "--profile"]) == 0
    text = capsys.readouterr().out
    assert f" on {gpu_adapter.device}\n" in text
    if gpu_spec == "cpu":
        assert "llvmpipe" in text or "lavapipe" in text.lower()
    img = Image.open(out)
    assert img.size == (512, 512) and img.mode == "L"
    a = np.asarray(img)
    assert a.min() < 40 and a.max() > 215  # levels(0.35, 0.65) stretches the noise
    assert a.std() > 30


def test_render_default_path_and_named_output(tmp_path, capsys):
    p = _write(tmp_path, "grain = perlin(freq=16, seed=3).levels(0.2, 0.8)\n", "g.pat")
    assert main(["render", str(p), "--size", "64", "--output", "grain"]) == 0
    assert (tmp_path / "g.grain.png").is_file()


def test_render_without_output_uses_last_value(tmp_path, capsys):
    p = _write(tmp_path, "grain = perlin()\nsoft = grain.blur(0.01)\n", "l.pat")
    assert main(["render", str(p), "--size", "64"]) == 0
    assert "rendering its last value 'soft'" in capsys.readouterr().out
    assert (tmp_path / "l.soft.png").is_file()
    empty = _write(tmp_path, "k = 3\n", "e.pat")
    assert main(["render", str(empty), "--size", "64"]) == 1
    err = capsys.readouterr().err
    assert "E209" in err and "Traceback" not in err


def test_render_unknown_name(tmp_path, capsys):
    p = _write(tmp_path, "grain = perlin()\nsoft = grain.blur(0.01)\n")
    assert main(["render", str(p), "--size", "64", "--output", "sotf"]) == 1
    err = capsys.readouterr().err
    assert "E201" in err and "did you mean 'soft'?" in err


def test_render_bad_device(tmp_path, capsys):
    p = _write(tmp_path, "grain = perlin()\n")
    assert main(["render", str(p), "--size", "64", "--output", "grain", "--device", "nosuchgpu"]) == 1
    assert "E503" in capsys.readouterr().err


def test_inspect(tmp_path, capsys):
    p = _write(tmp_path, "base = perlin(freq=8, seed=1)\ncrisp = base.levels(0.35, 0.65)\n", "i.pat")
    assert main(["inspect", str(p), "base", "crisp", "--size", "64", "-o", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "base (n0.out):" in out and "crisp (n1.out):" in out and "p99" in out
    assert (tmp_path / "out" / "i.base.png").is_file() and (tmp_path / "out" / "i.crisp.png").is_file()


def test_nodes_and_describe(capsys):
    assert main(["nodes"]) == 0
    out = capsys.readouterr().out
    assert "perlin" in out and "levels(x, in_lo=0" in out
    # the material constructs are available with their real call shapes
    assert any(line.startswith("material ") and "material(base, layers=[]" in line for line in out.splitlines())
    assert any(line.startswith("layer ") and "layer(name, surface, mask=1, height=keep()" in line
               for line in out.splitlines())
    assert main(["nodes", "--category", "noise", "--json"]) == 0
    j = json.loads(capsys.readouterr().out)
    assert "perlin" in [n["name"] for n in j["nodes"]]
    assert main(["describe", "levels", "blur"]) == 0
    out = capsys.readouterr().out
    assert "signature: levels(x, in_lo=0, in_hi=1, gamma=1, out_lo=0, out_hi=1)" in out
    assert "sigma  Length 0 to 0.25" in out
    assert main(["describe", "levles"]) == 1
    assert "did you mean 'levels'?" in capsys.readouterr().out


def test_entry_point_exit_codes(tmp_path):
    exe = Path(sys.executable).with_name("patina")
    if not exe.exists():
        pytest.skip("patina entry point not installed (run uv sync)")
    bad = _write(tmp_path, "import os\n")
    r = subprocess.run([str(exe), "check", str(bad)], capture_output=True, text=True)
    assert r.returncode == 1 and "E101" in r.stdout and "Traceback" not in r.stdout + r.stderr
    r = subprocess.run([str(exe), "check", str(EXEMPLAR)], capture_output=True, text=True)
    assert r.returncode == 0


STACK_RECIPE = """
base = surface(albedo="#808080", height=gradient())
rust = surface(albedo="#804020", roughness=0.9)
material(base=base, layers=[
    layer("rust", rust, mask=perlin(freq=4), height=height_blend(level=0.5)),
])
"""


def test_profile_names_stack_nodes_by_layer_and_material(tmp_path, capsys):
    """Per-node timings show expanded stack ids as layer:<name>:<part> / material:<part>."""
    import re

    p = tmp_path / "s.pat"
    p.write_text(STACK_RECIPE)
    assert main(["render", str(p), "--size", "64", "--all", "-o", str(tmp_path), "--profile"]) == 0
    text = capsys.readouterr().out
    assert "layer:rust:height_blend:" in text and "layer:rust:albedo:" in text
    assert "material:height_norm:" in text
    assert not re.search(r"\bn\d+:\w", text), text      # no raw expanded ids left


def test_timing_label():
    from patina.core.stack import timing_label

    doc = {"nodes": [{"id": "n1", "type": "surface", "params": {}, "inputs": {}},
                     {"id": "n2", "type": "layer", "params": {"name": "dirt", "height": {"mode": "add"}}},
                     {"id": "n3", "type": "material", "params": {}}],
           "names": {"base": "n1.out"}}
    assert timing_label("n2:h", doc) == "layer:dirt:add"
    assert timing_label("n2:vis4", doc) == "layer:dirt:visible_under_4"
    assert timing_label("n3:ao", doc) == "material:ao"
    assert timing_label("n3:nrm_enc", doc) == "material:normal_enc"
    assert timing_label("n1:def_albedo", doc) == "surface:base:default_albedo"
    assert timing_label("n2", doc) is None
