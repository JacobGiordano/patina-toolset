"""Diagnostics and docs: multiply factors (W251), layer height far from the height
below (W233), named height modes, stats on values that read `below`, W240/W250 agreement, small
layers with sub-texel strokes, height stuck at one end (W232), thin fractures, --against with an
image, A/B channel panels, 1:1 panel crops, tile_size and units, E601 on read-only folders."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from patina.cli import main
from patina.lang import compile_recipe


@pytest.fixture(autouse=True)
def _device(monkeypatch, gpu_spec):
    monkeypatch.setenv("PATINA_DEVICE", gpu_spec)


def _write(tmp_path: Path, text: str, name="r.pat") -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def _codes(diags) -> list[str]:
    return [d.code if hasattr(d, "code") else d["code"] for d in diags]


# --------------------------------------------------------------------------- 3. named height modes

NAMED_MODES = """
flush = replace(level=0.5, scale=0)
thin = add(thickness=0.02)
same = keep()
s = surface(albedo="#808080", height=fbm(freq=4, seed=1))
c = surface(albedo="#404040")
material(base=s, layers=[
    layer("a", c, mask=fbm(freq=8, seed=2).threshold(0.6), height=flush),
    layer("b", c, mask=fbm(freq=8, seed=3).threshold(0.7), height=thin),
    layer("c", c, mask=fbm(freq=8, seed=4).threshold(0.7), height=same),
])
"""


def test_height_mode_can_be_named():
    named = compile_recipe(NAMED_MODES)
    assert named.ok, named.diagnostics
    inline = compile_recipe(NAMED_MODES.replace("height=flush", "height=replace(level=0.5, scale=0)")
                            .replace("height=thin", "height=add(thickness=0.02)")
                            .replace("height=same", "height=keep()"))
    assert inline.ok
    assert named.ir_hash == inline.ir_hash


@pytest.mark.parametrize("text, code", [
    ("h = subtract(depth=0.2) + 1", "E204"),
    ("h = blur(replace(level=0.2), 0.01)", "E214"),
])
def test_named_height_mode_is_not_a_field(text, code):
    res = compile_recipe(text)
    assert not res.ok
    d = next(d for d in res.diagnostics if d.code == code)
    assert "height" in (d.hint or "")


def test_add_with_fields_is_still_arithmetic():
    res = compile_recipe("a = fbm(seed=1)\nb = add(a, 0.5)\nc = add(a, b)")
    assert res.ok, res.diagnostics
    assert [n["type"] for n in res.ir["nodes"]].count("add") == 2


# --------------------------------------------------------------------------- 4. stats on names that read below

BELOW_NAMES = """
seed = 3
rock = surface(albedo="#6b6259", roughness=0.8, height=fbm(freq=3, seed=2).levels(0.3, 0.7))
low = (1 - cavity(below.height, radius=0.01, strength=20)).levels(0.0, 0.6)
moss = surface(albedo="#4a5a2a", roughness=0.9)
dirt = surface(albedo="#c8bca8")
material(relief=0.01, base=rock, layers=[
    layer("moss", moss, mask=low, height=add(thickness=0.02)),
    layer("dirt", dirt, mask=low * 0.5, blend_albedo="multiply"),
])
"""


def test_below_names_are_named_per_layer():
    res = compile_recipe(BELOW_NAMES)
    assert res.ok, res.diagnostics
    assert "low@moss" in res.ir["names"] and "low@dirt" in res.ir["names"]
    assert "low" not in res.ir["names"]
    # names are not part of the IR hash: the hash is the one without them
    from patina.lang import ir as irmod

    doc = dict(res.ir)
    doc["names"] = {k: v for k, v in doc["names"].items() if "@" not in k}
    assert irmod.ir_hash(doc) == res.ir_hash


def test_stats_on_a_below_name_shows_each_layer(tmp_path, capsys):
    p = _write(tmp_path, BELOW_NAMES)
    assert main(["stats", str(p), "low", "--size", "64", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    names = [it["name"] for it in rep["items"]]
    assert names == ["low@moss", "low@dirt"]
    assert all("inside layer" in it["context"] for it in rep["items"])
    # the two differ: moss sees the rock, dirt sees the rock plus the moss
    assert rep["items"][0]["components"][""]["mean"] != rep["items"][1]["components"][""]["mean"]
    assert main(["stats", str(p), "low@dirt", "--size", "64"]) == 0
    assert "inside layer 'dirt'" in capsys.readouterr().out


def test_render_output_of_a_below_name_asks_which_layer(tmp_path, capsys):
    p = _write(tmp_path, BELOW_NAMES)
    assert main(["render", str(p), "--output", "low", "--size", "32", "-o", str(tmp_path / "x.png")]) == 1
    c = capsys.readouterr()
    out = c.out + c.err
    assert "low@moss" in out and "low@dirt" in out


# --------------------------------------------------------------------------- 8. --against with an image


def test_against_an_image_says_so(tmp_path, capsys):
    from PIL import Image

    p = _write(tmp_path, BELOW_NAMES)
    img = tmp_path / "old.png"
    Image.new("RGB", (4, 4)).save(img)
    assert main(["sheet", str(p), "--against", str(img), "--size", "64", "-o", str(tmp_path / "s.png")]) == 1
    c = capsys.readouterr()
    out = c.out + c.err
    assert "is an image, not a recipe" in out and "--against" in out and "not UTF-8" not in out


# --------------------------------------------------------------------------- 11. E601 on a read-only folder


def test_e601_says_read_only(tmp_path, monkeypatch, capsys):
    import errno

    from patina.core.diagnostics import write_error_hint

    assert "read-only" in write_error_hint(tmp_path / "x.png", OSError(errno.EROFS, "Read-only file system"))
    assert "permission" in write_error_hint(tmp_path / "x.png", OSError(errno.EACCES, "Permission denied"))
    other = write_error_hint(tmp_path / "x.png", OSError(errno.EIO, "x"))
    assert "looks writable" in other and "-o PATH" in other

    from PIL import Image

    def boom(self, *a, **k):
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(Image.Image, "save", boom)
    p = _write(tmp_path, BELOW_NAMES)
    assert main(["render", str(p), "--size", "32", "-o", str(tmp_path / "x.png")]) == 1
    c = capsys.readouterr()
    out = c.out + c.err
    assert "E601" in out and "read-only" in out and str(tmp_path) in out


# --------------------------------------------------------------------------- 1. W251 dark multiply factors

DAMP = """
seed = 5
wall = surface(albedo="#a08070", roughness=0.8, height=fbm(freq=4, seed=1))
damp = surface(albedo="{colour}", roughness=0.6)
material(relief=0.01, base=wall, layers=[
    layer("damp", damp, mask=fbm(freq=3, seed=2).smoothstep(0.45, 0.6), blend_albedo="multiply"),
])
"""


def _stats(tmp_path, capsys, text, size=128, extra=()):
    p = _write(tmp_path, text)
    assert main(["stats", str(p), "--size", str(size), "--json", *extra]) == 0
    return json.loads(capsys.readouterr().out)


def test_w251_dark_multiply_hex(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, DAMP.format(colour="#4a4643"))
    w = next(d for d in rep["diagnostics"] if d["code"] == "W251")
    assert "damp" in w["message"]
    assert "sRGB" in w["hint"] and "linear" in w["hint"]
    assert w["data"]["albedo_srgb"] == "#4a4643"
    assert w["data"]["factor_linear"][0] == pytest.approx(0.0685, abs=0.002)
    # the suggested hex multiplies by what #4a4643 reads as (0x4a / 255 = 0.29)
    from patina.lang.ir import hex_to_linear

    assert hex_to_linear(w["data"]["suggested_srgb"])[0] == pytest.approx(0x4A / 255, abs=0.01)


def test_w251_light_tint_is_quiet(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, DAMP.format(colour="#d0c8c0"))
    assert "W251" not in _codes(rep["diagnostics"])


# --------------------------------------------------------------------------- 2. W233 slab far from the height below

CHIPS = """
seed = 18
matrix = surface(albedo="#c8c0b4", roughness=0.4, height=0.5 + 0.01 * fbm(freq=8, seed=1))
chip = surface(albedo="#303030", roughness=0.3)
chips = scatter(count=300, size=0.02, profile="flat", seed=2)
material(relief=0.005, base=matrix, layers=[
    layer("chips", chip, mask=chips.threshold(0.5), height={mode}),
])
"""


def test_w233_replace_level_is_a_full_unit_proud(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, CHIPS.format(mode="replace(level=0.5)"))
    w = next(d for d in rep["diagnostics"] if d["code"] == "W233")
    assert "chips" in w["message"] and "above" in w["message"]
    assert "p is 1" in w["hint"] and "keep()" in w["hint"] and "scale=0" in w["hint"]
    assert w["data"]["step"] == pytest.approx(1.0, abs=0.05)
    assert w["data"]["suggested_level"] == pytest.approx(0.505, abs=0.02)


@pytest.mark.parametrize("mode", ["replace(level=0.505, scale=0)", "keep()", "add(thickness=0.01)"])
def test_w233_flush_idioms_are_quiet(tmp_path, capsys, mode):
    rep = _stats(tmp_path, capsys, CHIPS.format(mode=mode))
    assert "W233" not in _codes(rep["diagnostics"])


# --------------------------------------------------------------------------- 5. W240 / W250 agree

DIRT_ON_METAL = """
seed = 4
plates = tiles(count=(2, 2), gap=0.01, bevel=0.02)
steel  = surface(albedo="#a9abae", metallic=1, roughness=0.35,
                 height=plates.height + 0.05 * fbm(freq=16, seed=1))
film   = surface(albedo="#d6cfc4", roughness=0.6)
caked  = surface(albedo="#5a4e42", metallic=0, roughness=0.95)
creases = 1 - cavity(below.height, radius=0.01, strength=25)
material(relief=0.01, base=steel, layers=[
    layer("film", film, mask=fbm(freq=6, seed=2).levels(0.35, 0.65), blend_albedo="multiply"),
    layer("caked", caked, mask={mask},
          height=add(thickness=0.01)),
])
"""


def _sheet(tmp_path, capsys, text, size=256):
    p = _write(tmp_path, text)
    assert main(["sheet", str(p), "--size", str(size), "--json", "-o", str(tmp_path / "s.png")]) == 0
    return json.loads(capsys.readouterr().out)


def test_dirt_on_metal_example_has_no_w240_w250(tmp_path, capsys):
    rep = _sheet(tmp_path, capsys, DIRT_ON_METAL.format(mask="(creases + 0.2 * fbm(freq=48, seed=3)).smoothstep(0.55, 0.58)"))
    codes = _codes(rep["diagnostics"])
    assert "W240" not in codes and "W250" not in codes and "W251" not in codes
    caked = next(L for L in rep["layers"] if L["name"] == "caked")
    assert caked["coverage_pct"] > 3


def test_w240_names_the_soft_metallic_layer(tmp_path, capsys):
    rep = _sheet(tmp_path, capsys, DIRT_ON_METAL.format(mask="fbm(freq=6, seed=7) * (0.9 + 0.1 * creases)"))
    w = next(d for d in rep["diagnostics"] if d["code"] == "W240")
    assert "'caked' set metallic" in w["hint"] and "smoothstep" in w["hint"] and "multiply film" in w["hint"]


# --------------------------------------------------------------------------- 6. small strokes, flattened height

HAIRS = """
seed = 19
cloth = surface(albedo="#8a6a44", roughness=0.9, height=fbm(freq=8, seed=1))
fuzz = surface(albedo="#c8b090")
hair = scratches(count=400, length=(0.01, 0.03), width=0.0012, angle_spread=360, seed=2)
material(relief=0.01, base=cloth, layers=[
    layer("hair", fuzz, mask=hair.smoothstep(0.02, 0.2), small=True),
])
"""


def test_small_layer_still_names_a_subtexel_stroke(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, HAIRS, size=256)
    w = next(d for d in rep["diagnostics"] if d["code"] == "W210")
    # stats shows the stroke note once, under the first channel; the hint points to it
    notes = [n for it in rep["items"] for n in it.get("notes", [])]
    assert "(small)" in w["message"] and any("texels wide at 256 px" in n for n in notes)
    assert "see its note above" in w["hint"] and "from 1024 px up" in w["hint"]


WEAVE = """
seed = 19
w = weave(count=24, width=0.82, rough=0)
h = warp({shape}, amount=0.006, freq=7, seed=11)
material(relief=0.01, base=surface(albedo="#8a6a44", roughness=0.9, height=h), layers=[])
"""


def test_w232_clipped_weave(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, WEAVE.format(shape="w.height.smoothstep(0, 0.55)"), size=256)
    w = next(d for d in rep["diagnostics"] if d["code"] == "W232")
    assert "top" in w["message"] and "smoothstep" in w["hint"] and "base" in w["hint"]
    rep = _stats(tmp_path, capsys, WEAVE.format(shape="w.height.levels(gamma=1.3)"), size=256)
    assert "W232" not in _codes(rep["diagnostics"])


def test_w232_quiet_on_tile_plateaus(tmp_path, capsys):
    text = ('t = tiles(count=(4, 4), gap=0.01)\n'
            'material(relief=0.01, base=surface(albedo="#808080", height=t.height.levels(0, 0.5)), layers=[])\n')
    rep = _stats(tmp_path, capsys, text, size=128)
    # tiles are flat on top by design: the levels sits at its top there, but its input was flat already
    assert "W232" not in _codes(rep["diagnostics"])
    text = 't = tiles(count=(4, 4), gap=0.01)\nmaterial(relief=0.01, base=surface(albedo="#808080", height=t.height), layers=[])\n'
    rep = _stats(tmp_path, capsys, text, size=128)
    assert "W232" not in _codes(rep["diagnostics"])


# --------------------------------------------------------------------------- 7. thin fractures


def test_thin_fractures_are_named(tmp_path, capsys):
    text = """
seed = 12
rock = surface(albedo="#808080", roughness=0.8, height=fbm(freq=4, seed=1))
cr = fractures(width=0.0016, seed=2)
material(relief=0.01, base=rock, layers=[
    layer("crack", surface(albedo="#202020"), mask=cr.threshold(0.5), height=subtract(depth=0.3), small=True),
])
"""
    rep = _stats(tmp_path, capsys, text, size=256, extra=("cr",))
    w = next(d for d in rep["diagnostics"] if d["code"] == "W210")
    assert "fractures(width=0.0016)" in w["hint"] and "see its note above" in w["hint"]
    item = rep["items"][0]
    assert any("fractures(width=0.0016)" in n and "peak near" in n for n in item.get("notes", []))


# --------------------------------------------------------------------------- 9. 1:1 panels and crops


def test_crop_strip_is_small_and_1to1(tmp_path, capsys):
    from PIL import Image

    p = _write(tmp_path, BELOW_NAMES)
    out = tmp_path / "c.png"
    assert main(["sheet", str(p), "--size", "256", "--crop", "64,32,96", "--json", "-o", str(out)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["kind"] == "panels" and rep["crop"] == [64, 32, 96, 96]
    assert rep["panel_keys"] == ["rake_ul", "albedo", "roughness", "height"]
    img = Image.open(out)
    assert img.size[0] == 4 * 96 + 5 * 8
    # the albedo crop equals the same region of the inspect PNG (one texel per pixel)
    assert main(["inspect", str(p), "albedo", "--size", "256", "-o", str(tmp_path)]) == 0
    capsys.readouterr()
    ins = Image.open(next(tmp_path.glob("r.albedo.png"))).convert("RGB")
    import numpy as np

    want = np.asarray(ins)[32:128, 64:160]
    x0 = 8 + 96 + 8
    y0 = 8 + 20
    got = np.asarray(img.convert("RGB"))[y0:y0 + 96, x0:x0 + 96]
    assert np.abs(got.astype(int) - want.astype(int)).max() <= 1


def test_panels_bad_key_and_bad_crop(tmp_path, capsys):
    p = _write(tmp_path, BELOW_NAMES)
    assert main(["sheet", str(p), "--size", "128", "--panels", "albdo", "-o", str(tmp_path / "x.png")]) == 1
    assert "did you mean 'albedo'" in capsys.readouterr().err
    assert main(["sheet", str(p), "--size", "128", "--crop", "100,100,64", "-o", str(tmp_path / "x.png")]) == 1
    assert "inside the 128 x 128" in capsys.readouterr().err


def test_mcp_render_crop(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from patina import mcp_server as M
    from tests.test_mcp_server import call, texts  # noqa: PLC0415

    monkeypatch.setenv(M.OUT_ENV, str(tmp_path / "mcp-out"))

    res = call("render", recipe=BELOW_NAMES, size=128, panels=["albedo"], crop=[0, 0, 64])
    head = json.loads(texts(res)[0].rsplit("\n\n", 1)[1])
    from PIL import Image

    assert Image.open(head["image"]["path"]).size[0] == 64 + 16


# --------------------------------------------------------------------------- 10. tile_size and units

TILED = 'r = surface(albedo="#808080", height=fbm(freq=4, seed=1))\nmaterial(relief=0.01, base=r{extra})\n'


def test_tile_size_only_in_ir_when_given_and_changes_no_value(tmp_path, capsys):
    plain = compile_recipe(TILED.format(extra=""))
    sized = compile_recipe(TILED.format(extra=", tile_size=2.0"))
    assert plain.ok and sized.ok
    mat = lambda r: next(n for n in r.ir["nodes"] if n["type"] == "material")  # noqa: E731
    assert "tile_size" not in mat(plain)["params"] and mat(sized)["params"]["tile_size"] == 2.0
    a = _stats(tmp_path, capsys, TILED.format(extra=""), size=64)
    b = _stats(tmp_path, capsys, TILED.format(extra=", tile_size=2.0"), size=64)
    assert a["items"] == b["items"]
    assert b["tile_size"] == 2.0 and b["texel_mm"] == pytest.approx(31.25)
    p = _write(tmp_path, TILED.format(extra=", tile_size=2.0"))
    assert main(["stats", str(p), "--size", "512"]) == 0
    assert "one texel = 3.91 mm at 512 px" in capsys.readouterr().out


def test_normals_and_ao_follow_a_tile_that_is_not_square():
    """The same waves and grooves in metres, across and down a tile of 1 m x 2 m, must come out equally steep and equally dark."""
    from patina.core.evaluator import evaluate

    def maps(height):
        r = compile_recipe(f'r = surface(albedo="#808080", height={height})\nmaterial(relief=0.02, base=r, tile_size=(1.0, 2.0))\n')
        assert r.ok, r.diagnostics
        f = evaluate(r.ir, size=(512, 512), outputs=["normal", "ao"]).fields
        return f["normal"], f["ao"]

    n, _ = maps("waves(freq=(4, 0))")            # a wave every 25 cm: slope up to relief x pi x 4
    assert np.abs(n[..., 0] / n[..., 2]).max() == pytest.approx(0.02 * np.pi * 4, rel=0.02)
    n, _ = maps("waves(freq=(0, 8))")
    assert np.abs(n[..., 1] / n[..., 2]).max() == pytest.approx(0.02 * np.pi * 4, rel=0.02)
    across, down = (maps(f'waves(shape="square", freq={f})')[1] for f in ("(16, 0)", "(0, 32)"))
    assert across.min() < 0.75 and down.min() == pytest.approx(across.min(), abs=0.03)


def test_tile_size_out_of_range():
    res = compile_recipe(TILED.format(extra=", tile_size=(1, 200)"))
    assert {"E205", "W205"} & set(_codes(res.diagnostics))
    res = compile_recipe(TILED.format(extra=", tile_size=0"))
    assert {"E205", "W205"} & set(_codes(res.diagnostics))


def test_units_command(capsys):
    assert main(["units", "--tile", "2", "5mm", "3cm", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["rows"]
    assert rows[0]["fraction"] == pytest.approx(0.0025) and rows[0]["scatter_size"] == pytest.approx(0.00125)
    assert rows[1]["repeats"] == 67 and rows[0]["texels"] == pytest.approx(1.28)
    assert main(["units", "5mm"]) == 1


def test_thin_stroke_hint_in_mm(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, HAIRS.replace("material(relief=0.01,", "material(relief=0.01, tile_size=0.25,"),
                 size=256)
    w = next(d for d in rep["diagnostics"] if d["code"] == "W210")
    assert "0.3 mm on a 0.25 m tile" in w["hint"]


def test_guide_dirt_on_metal_example_has_no_warnings(tmp_path, capsys):
    import re

    from patina import cli

    block = re.findall(r"```python\n(.*?)```", cli.guide_text("layers"), re.S)[3]
    assert "caked" in block
    rep = _sheet(tmp_path, capsys, block)
    assert not {"W240", "W250", "W251"} & set(_codes(rep["diagnostics"]))
