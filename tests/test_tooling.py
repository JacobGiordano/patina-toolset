"""Tooling: describe for stack words, W210/W250 hints, small layers, stats, 1:1 sheets, check
warnings (W271 mask range, W272 unused names), per-layer 'on top' shares, documented conventions."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from patina.cli import main
from patina.lang import compile_recipe
from patina.lang.keywords import KEYWORDS


@pytest.fixture(autouse=True)
def _device(monkeypatch, gpu_spec):
    monkeypatch.setenv("PATINA_DEVICE", gpu_spec)


def _write(tmp_path: Path, text: str, name="r.pat") -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


# --------------------------------------------------------------------------- 1. describe


def test_describe_height_max_has_units_and_example(capsys):
    assert main(["describe", "height_max"]) == 0
    out = capsys.readouterr().out
    assert "level" in out and "raw stack height units" in out
    assert "example:" in out and "height_max(level=" in out


def test_describe_add_shows_node_and_height_mode(capsys):
    assert main(["describe", "add"]) == 0
    out = capsys.readouterr().out
    assert "add  (math" in out and "add(thickness=1)  (height mode" in out


def test_describe_json_keywords(capsys):
    assert main(["describe", "subtract", "alpha_of", "--json"]) == 0
    recs = json.loads(capsys.readouterr().out)
    kinds = [(r["name"], r["kind"]) for r in recs]
    assert ("subtract", "height_mode") in kinds    # the math node is sub, so only one entry
    assert ("subtract", "node") not in kinds
    assert ("alpha_of", "layer_reference") in kinds
    hm = next(r for r in recs if r["kind"] == "height_mode")
    assert hm["params"][0]["name"] == "depth"


def test_describe_unknown_suggests_height_mode(capsys):
    assert main(["describe", "hieght_max"]) == 1
    assert "height_max" in capsys.readouterr().out


# Names the keyword examples use but do not define.
_PRELUDE = """
coat = fbm(freq=4, seed=1).smoothstep(0.4, 0.6)
tyre_print = waves(freq=(0, 16))
lane = gradient(freq=(1, 0))
leaves = scatter(count=40, size=0.04, seed=2)
damp = fbm(freq=3, seed=3)
blotches = fbm(freq=5, seed=4).levels(0.5, 0.8)
rust = surface(albedo="#6b3214", roughness=0.9)
slush = surface(albedo="#9aa0a4", roughness=0.3)
base = surface(albedo="#6b6259", roughness=0.8, height=fbm(freq=3, seed=9))
"""


@pytest.mark.parametrize("name", sorted(KEYWORDS))
def test_keyword_examples_compile(name):
    k = KEYWORDS[name]
    lines = list(k.example)
    defs, layer_line = lines[:-1], lines[-1]
    layers = [layer_line]
    if name in ("mask_of", "alpha_of"):
        # they read an earlier layer: put one in front
        earlier = "paint" if name == "mask_of" else "snow"
        layers.insert(0, f'layer("{earlier}", surface(albedo="#ffffff"), mask=coat, height=add(thickness=0.1))')
    src = _PRELUDE + "\n".join(defs) + "\nmaterial(base=base, layers=[\n    " + ",\n    ".join(layers) + "\n])\n"
    r = compile_recipe(src)
    assert r.ok, [(d.code, d.message) for d in r.diagnostics]


# --------------------------------------------------------------------------- 2. W210 / W250, 7. on top

SMALL = """
base = surface(albedo="#8a8a8a", roughness=0.6, height=fbm(freq=4, seed=1))
nails = scatter(count=6, size=0.006, seed=2)
material(relief=0.01, base=base, layers=[
    layer("nails", surface(albedo="#777777"), mask=nails.threshold(0.2), small=True),
    layer("cracks", surface(albedo="#555555"), mask=scratches(count=5, width=0.0008, seed=3).threshold(0.5)),
    layer("sand", surface(albedo="#a08a66"), height=height_max(level=0.1, scale=0.0)),
    layer("paint", surface(albedo="#2f5d3a"),
          mask=fbm(freq=4, seed=4).smoothstep(0.45, 0.55) * fbm(freq=3, seed=5).threshold(0.95)),
    layer("gone", surface(albedo="#666666"), mask=fbm(freq=2, seed=6).threshold(0.99), small=True),
])
"""


def _render_all(tmp_path, text, capsys):
    p = _write(tmp_path, text)
    assert main(["render", str(p), "--all", "-o", str(tmp_path / "o"), "--size", "256"]) == 0
    return capsys.readouterr()


def test_small_flag_in_ir_only_when_true():
    r = compile_recipe(SMALL)
    assert r.ok
    layers = {n["params"]["name"]: n["params"] for n in r.ir["nodes"] if n["type"] == "layer"}
    assert layers["nails"]["small"] is True and "small" not in layers["cracks"]
    bad = compile_recipe(SMALL.replace("small=True)", 'small="yes")', 1))
    assert not bad.ok and bad.diagnostics[0].code == "E204"


def test_w210_hints_name_the_cause(tmp_path, capsys):
    cap = _render_all(tmp_path, SMALL, capsys)
    err = cap.err
    warned = {line.split("'")[1] for line in err.splitlines() if line.startswith("W210")}
    assert "nails" not in warned                      # small=True and it shows
    assert "gone" in warned and "covers nothing at all" in err   # small=True but empty
    assert {"cracks", "sand", "paint"} <= warned
    assert "texels wide at 256 px" in err             # the sub-texel stroke
    assert "never above threshold(level=0.95)" in err  # the empty factor of paint
    assert "level=" in err and "would show it" in err  # sand's height comparison
    assert "small=True" in err


def test_on_top_shares_add_up(tmp_path, capsys):
    from patina.core.evaluator import evaluate

    src = SMALL.replace("level=0.1", "level=0.5")
    r = compile_recipe(src)
    res = evaluate(r.ir, size=(128, 128), outputs=["albedo"])
    m = res.material
    total = m["base_on_top"] + sum(L["on_top"] for L in m["layers"])
    assert total == pytest.approx(100.0, abs=0.2)
    for L in m["layers"]:
        assert L["on_top"] <= L["coverage"] + 1e-3


def test_existing_outputs_unchanged_by_the_statistics(tmp_path):
    """The on-top statistics nodes add work but never change a channel."""
    from patina.core.evaluator import evaluate
    import numpy as np

    r = compile_recipe(SMALL)
    a = evaluate(r.ir, size=(64, 64), outputs=["albedo", "height"])
    b = evaluate(r.ir, size=(64, 64), outputs=["layer:paint.albedo", "base.height"])
    assert a.material is not None and b.material is None
    assert np.array_equal(a.fields["albedo"], evaluate(r.ir, size=(64, 64), outputs=["albedo"]).fields["albedo"])


W250 = """
steel = surface(albedo="#8f9296", metallic=1.0, roughness=0.3, height=fbm(freq=4, seed=1))
material(relief=0.01, base=steel, layers=[
    layer("soot", surface(albedo="#050505"), mask=fbm(freq=3, seed=4).smoothstep(0.3, 0.35)),
])
"""


def test_w250_names_the_layer(tmp_path, capsys):
    p = _write(tmp_path, W250)
    assert main(["sheet", str(p), "--size", "64", "--json", "-o", str(tmp_path / "s.png")]) == 0
    rep = json.loads(capsys.readouterr().out)
    w = next(d for d in rep["diagnostics"] if d["code"] == "W250")
    assert w["data"]["by_layer"][0]["layer"] == "soot"
    assert "'soot'" in w["hint"] and "metallic=0" in w["hint"]
    names = [L["name"] for L in rep["layers"]]
    assert names[0] == "base" and "on_top_pct" in rep["layers"][1]


def test_ab_readout_has_layers_and_warnings_of_both(tmp_path, capsys):
    a = _write(tmp_path, W250, "a.pat")
    b = _write(tmp_path, W250.replace("0.3, 0.35", "0.6, 0.65"), "b.pat")
    assert main(["sheet", str(a), "--against", str(b), "--size", "64", "-o", str(tmp_path / "ab.png")]) == 0
    out = capsys.readouterr().out
    assert "A: Layer coverage" in out and "B: Layer coverage" in out
    assert "Warnings of A:" in out and ("Warnings of B:" in out or "B: no warnings." in out)


# --------------------------------------------------------------------------- 4. stats


def test_stats_numbers_only(tmp_path, capsys):
    p = _write(tmp_path, SMALL)
    assert main(["stats", str(p), "base.height", "nails.id", "--above", "0.3,0.6", "--size", "64", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert sorted(x.name for x in tmp_path.iterdir()) == ["r.pat"]          # no image written
    h = rep["items"][0]
    assert h["unit"] == "raw height units" and set(h["components"][""]["above"]) == {"0.3", "0.6"}
    c = h["components"][""]
    assert c["min"] <= c["p1"] <= c["p5"] <= c["p50"] <= c["p95"] <= c["p99"] <= c["max"]
    assert rep["items"][1]["type"] == "Id" and rep["items"][1]["distinct_ids"] >= 2
    assert rep["layers"][0]["name"] == "base" and any(L.get("small") for L in rep["layers"])
    assert any(d["code"] == "W210" for d in rep["diagnostics"])


def test_stats_text_default_channels(tmp_path, capsys):
    p = _write(tmp_path, W250)
    assert main(["stats", str(p), "--size", "32"]) == 0
    out = capsys.readouterr().out
    assert "albedo (" in out and "roughness (" in out and "share above" in out
    assert "soot" in out and "on top" in out and "no image written" in out


def test_stats_needs_names_without_material(tmp_path, capsys):
    p = _write(tmp_path, "x = perlin(freq=4)\n")
    assert main(["stats", str(p)]) == 1
    assert main(["stats", str(p), "x", "--size", "32"]) == 0


# --------------------------------------------------------------------------- 5. 1:1 sheet


def test_one_to_one_sheet_matches_inspect(tmp_path, capsys):
    import numpy as np
    from PIL import Image

    from patina.preview.sheet import GAP, LABEL, one_to_one_width

    p = _write(tmp_path, W250)
    assert main(["sheet", str(p), "--size", "128", "--one-to-one", "-o", str(tmp_path / "s.png")]) == 0
    assert main(["inspect", str(p), "albedo", "--size", "128", "-o", str(tmp_path)]) == 0
    s = np.asarray(Image.open(tmp_path / "s.png").convert("RGB"))
    assert s.shape[1] == one_to_one_width(128)
    y = GAP + (128 + LABEL + GAP) + LABEL
    panel = s[y:y + 128, GAP:GAP + 128]
    ref = np.asarray(Image.open(tmp_path / "r.albedo.png").convert("RGB"))
    # the same texels; on a real GPU the sheet's evaluation (more outputs in one pass) may round
    # a few values one step differently (FMA contraction), so allow 1/255 on under 1% of pixels
    d = np.abs(panel.astype(int) - ref.astype(int))
    assert d.max() <= 1 and (d > 0).mean() < 0.01, (d.max(), (d > 0).mean())


def test_one_to_one_limits(tmp_path, capsys):
    p = _write(tmp_path, W250)
    assert main(["sheet", str(p), "--size", "2048", "--one-to-one"]) == 1
    assert main(["sheet", str(p), "--size", "128", "--one-to-one", "--width", "1536"]) == 1
    assert "E213" in capsys.readouterr().err


# --------------------------------------------------------------------------- 6. check: W271, W272

W27 = """
gap = worley(scale=6, seed=1).border.smoothstep(0.05, 0.1)
patch = fbm(freq=3, seed=2)
leftover = perlin(freq=4, seed=3)
_kept = perlin(freq=4, seed=5)
def never(x):
    return x
moss = gap * (0.3 + 1.3 * patch)
tint = mix("#202020", "#808080", patch * 2)
fine = mix("#202020", "#808080", patch)
material(relief=0.01, base=surface(albedo=tint, roughness=0.5), layers=[
    layer("moss", surface(albedo="#4a5a2a"), mask=moss),
    layer("edge", surface(albedo="#333333"), mask=gap - gap.blur(0.01)),
    layer("ok", surface(albedo=fine), mask=gap * patch),
])
"""


def _codes(diags, code):
    return [d for d in diags if d.code == code]


def test_w272_unused_names():
    r = compile_recipe(W27)
    assert r.ok
    names = sorted(d.data["name"] for d in _codes(r.diagnostics, "W272"))
    assert names == ["leftover", "never"]            # _kept is exempt; used names are not reported
    assert not _codes(compile_recipe("a = perlin()\nb = fbm()\n").diagnostics, "W272")   # no material


def test_w271_static_at_check():
    r = compile_recipe(W27)
    w = _codes(r.diagnostics, "W271")
    msgs = " ".join(d.message for d in w)
    assert "layer 'moss'" in msgs and "mix(): the weight t" in msgs
    assert "edge" not in msgs and "'ok'" not in msgs     # x - blur(x) is not bounded; gap * patch is fine
    moss = next(d for d in w if "moss" in d.message)
    assert moss.data["range"][1] == pytest.approx(1.6) and "`1.3 * patch`" in moss.hint


def test_w271_small_estimate_waits_for_the_render(tmp_path, capsys):
    """An estimate only a little outside 0..1 is not reported by check; a render measures it."""
    src = W27.replace("0.3 + 1.3 * patch", "0.7 + 0.35 * patch").replace("patch * 2", "patch")
    r = compile_recipe(src)
    assert not _codes(r.diagnostics, "W271")
    p = _write(tmp_path, src)
    assert main(["stats", str(p), "--size", "64", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert not [d for d in rep["diagnostics"] if d["code"] == "W271"]   # never above 1 in practice


def test_w271_measured_replaces_estimate(tmp_path, capsys):
    p = _write(tmp_path, W27)
    assert main(["stats", str(p), "--size", "64", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    w = [d for d in rep["diagnostics"] if d["code"] == "W271"]
    assert w and all(d["data"]["measured"] for d in w)
    assert all("in this render" in d["message"] for d in w)


# --------------------------------------------------------------------------- 8. documented conventions


def _fields(src, names, size=64):
    from patina.core.evaluator import evaluate

    r = compile_recipe(src)
    assert r.ok, [d.message for d in r.diagnostics]
    refs = [r.ir["names"][n] for n in names]
    res = evaluate(r.ir, size=(size, size), outputs=refs)
    return [res.fields[x] for x in refs]


def test_waves_and_gradient_phase_conventions():
    import numpy as np

    n = 64
    w0, w1, g0, g1, v = _fields("""
w0 = waves(freq=(1, 0))
w1 = waves(freq=(1, 0), phase=0.125)
g0 = gradient(freq=(1, 0))
g1 = gradient(freq=(1, 0), phase=0.25)
v = waves(freq=(0, 1), phase=0.125)
""", ["w0", "w1", "g0", "g1", "v"], n)
    assert abs(int(np.argmax(w0[0])) - n / 8) <= 1          # peak at 1/8 cycle
    assert int(np.argmax(w1[0])) in (0, n - 1)               # phase 0.125: peak on the border
    assert abs(int(np.argmax(g0[0])) - n / 4) <= 1
    assert int(np.argmax(g1[0])) in (0, n - 1)
    assert int(np.argmax(v[:, 0])) in (0, n - 1)             # (0, k): same along y


def test_offset_moves_right_and_down():
    import numpy as np

    a, b = _fields("""
d = scatter(count=1, size=0.05, evenness=1, value=(1, 1), scale=(1, 1))
o = d.offset(shift=(0.25, 0.25))
""", ["d", "o"])
    ya, xa = np.unravel_index(np.argmax(a), a.shape)
    yb, xb = np.unravel_index(np.argmax(b), b.shape)
    assert (xb - xa) % 64 == 16 and (yb - ya) % 64 == 16


def test_rows_without_end_joints():
    import numpy as np

    t, h = _fields("""
t = tiles(count=(1, 4), gap=0.02, bevel=0.01, height_var=0.3, row_offset=0.5, seed=3)
h = max(t.height, t.height.offset(shift=(0.5, 0)))
""", ["t", "h"])
    assert np.abs(t - t[:, :1]).max() > 0.5                 # tiles alone: an end joint per row
    assert np.abs(h - h[:, :1]).max() == 0.0                # the max of both: rows only


def test_scatter_same_seed_same_placement():
    """The documented guarantee: placement and ids depend on seed, count and evenness only."""
    import numpy as np

    variants = [', size=0.008', ', size=0.008, shape="square"', ', size=0.008, profile="cone", value=(0.2, 0.4)',
                ', size=0.012, scale=(0.5, 1)', ', size=0.008, angle=30, angle_spread=10',
                ', size=0.008, stamp=fbm(seed=9)']
    src = "\n".join(f"s{i} = scatter(count=24, evenness=0.5, seed=3{v})" for i, v in enumerate(variants))
    fields = _fields(src, [f"s{i}" for i in range(len(variants))], 256)

    def centres(src_i):
        r = compile_recipe(src)
        from patina.core.evaluator import evaluate

        ref = r.ir["names"][f"s{src_i}"].partition(".")[0] + ".id"
        ids = evaluate(r.ir, size=(256, 256), outputs=[ref]).fields[ref]
        out = {}
        for i in np.unique(ids):
            if i:
                ys, xs = np.nonzero(ids == i)
                out[int(i)] = (xs.mean(), ys.mean())
        return out

    base = centres(0)
    assert len(base) == 24
    for i in range(1, len(variants)):
        c = centres(i)
        assert set(c) == set(base), variants[i]
        assert max(max(abs(c[k][0] - base[k][0]), abs(c[k][1] - base[k][1])) for k in base) < 1.0, variants[i]
    assert fields  # the heights differ, the placement does not
