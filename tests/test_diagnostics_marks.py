"""Behaviour and diagnostics: seep's length_by and the source, the real height change
of subtract/add layers, W210 through `1 - x`, hidden partner layers, parity with odd counts, joint
depth against width, near-black albedo from stacked multiplies, sizes in mm in E205, colonies cover
readouts, per-layer albedo in stats, and the asset seams readout on flat colours."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from patina.cli import main


@pytest.fixture(autouse=True)
def _device(monkeypatch, gpu_spec):
    monkeypatch.setenv("PATINA_DEVICE", gpu_spec)


def _write(tmp_path: Path, text: str, name="r.pat") -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def _stats(tmp_path, capsys, text, size=128, names=()):
    p = _write(tmp_path, text)
    assert main(["stats", str(p), *names, "--size", str(size), "--json"]) == 0
    return json.loads(capsys.readouterr().out)


def _diag(rep, code):
    return [d for d in rep["diagnostics"] if d["code"] == code]


def _item(rep, name):
    return next(i for i in rep["items"] if i["name"] == name)


# --------------------------------------------------------------------------- seep(length_by=)

SEEP = """
b = tiles(count=(4, 8), row_offset=0.5, gap=0.012, bevel=0.004, height_var=0.15, wear=0.4, seed=1)
pos = tiles(count=(1, 1), gap=0, bevel=0, align="edge").uv.y
damp = pos.smoothstep(0.6, 0.7)
joints = b.edge.threshold(0.5)
plain = seep(joints, angle=-90, length=0.05, length_by=damp, seed=2)
gated = seep(joints * damp, angle=-90, length=0.05, length_by=damp, seed=2)
material(base=surface(albedo="#804030", height=plain.out + gated.out))
"""


def test_seep_length_by_keeps_the_source_and_the_idiom_gates_it(tmp_path, capsys):
    _stats(tmp_path, capsys, SEEP, names=["plain", "gated", "joints"])
    # top of the wall (dry): the plain seep still covers the joints, the gated one is empty there
    from patina.cli import _fields, load

    doc, _, _ = load(str(tmp_path / "r.pat"))
    f = _fields(doc, [doc["names"]["plain"], doc["names"]["gated"], doc["names"]["joints"]], 128)
    plain, gated, joints = (np.asarray(f[doc["names"][k]]).reshape(128, 128) for k in ("plain", "gated", "joints"))
    top = slice(0, 64)
    assert plain[top][joints[top] > 0.5].mean() > 0.45      # length_by 0: the source still shows
    assert gated[top].max() < 0.05
    assert gated[110:][joints[110:] > 0.5].mean() > 0.9


# --------------------------------------------------------------------------- W234

SCALED = """
pits = fbm(freq=12, seed=2).levels(0.45, 0.55)
rock = surface(albedo="#808080", roughness=0.8, height=fbm(freq=4, seed=1))
fresh = surface(albedo="#a06040", roughness=0.9, height={height})
material(relief=0.006, tile_size=2.0, base=rock, layers=[
    layer("spall", fresh, mask=pits, height=subtract(depth=0.7)),
])
"""


def test_w234_gives_the_real_change_of_a_scaled_subtract(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, SCALED.format(height="fbm(freq=40, seed=3) * 0.4"))
    w = _diag(rep, "W234")
    assert len(w) == 1
    msg = w[0]["message"]
    assert "subtract(depth=0.7) lowers the height by only" in msg and " mm" in msg
    lo, mid, hi = w[0]["data"]["change_raw"]
    assert hi < 0.7 * 0.4 + 1e-6 and mid < 0.2
    assert "levels(0," in w[0]["hint"] and "depth=" in w[0]["hint"]


@pytest.mark.parametrize("height", ["fbm(freq=40, seed=3)", "0.4 + 0.6 * fbm(freq=40, seed=3)",
                                    "fbm(freq=40, seed=3).levels(0.45, 0.5) * 0.4 + pits"])
def test_no_w234_when_the_surface_height_reaches_one(tmp_path, capsys, height):
    rep = _stats(tmp_path, capsys, SCALED.format(height=height))
    assert not _diag(rep, "W234")


def test_no_w234_for_a_shape_in_the_surface_height(tmp_path, capsys):
    # the guide's idiom: no mask, the surface height is the shape (a gouge), zero elsewhere
    text = """
gouge = points([(0.4, 0.4)], size=0.06, profile="dome")
rock = surface(albedo="#808080", roughness=0.8, height=fbm(freq=4, seed=1))
material(relief=0.006, base=rock, layers=[
    layer("gouge", surface(height=gouge), height=subtract(depth=0.9)),
])
"""
    rep = _stats(tmp_path, capsys, text)
    assert not _diag(rep, "W234")


# --------------------------------------------------------------------------- W210 through 1 - x, W214

# exact chips: at 128 px each is 1.3 texels in radius, and this is about the warning's share, not the look of a chip
CHIPS = """
seed = 3
chips = scatter(shape="chip", count={count}, size=0.01, profile="cone", softness=0.0, seed=21, outline="clean")
bare = chips.threshold(0.5)
steel = surface(albedo="#6b3214", roughness=0.9)
primer = surface(albedo="#7a7872", roughness=0.7)
paint = surface(albedo="#22365a", roughness=0.45)
material(relief=0.01, base=steel, layers=[
    layer("primer", primer, mask={primer}, height=add(thickness=0.02)),
    layer("paint", paint, mask={paint}, height=add(thickness=0.03)),
])
"""


def test_w210_for_a_layer_with_almost_no_holes(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, CHIPS.format(count=3, primer="1 - bare", paint="invert(bare.dilate(0.003))"))
    w = [d for d in _diag(rep, "W210") if "holes" in d["message"]]
    names = {d["data"]["layer"] for d in w}
    assert names == {"primer", "paint"}, [d["message"] for d in w]
    d = next(d for d in w if d["data"]["layer"] == "primer")
    assert "`1 - bare`" in d["message"] and "'bare'" in d["message"]
    assert "holes" in d["hint"] and "small=True" in d["hint"]


def test_no_w210_holes_with_enough_chips_or_small(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, CHIPS.format(count=400, primer="1 - bare", paint="1 - bare.dilate(0.003)"))
    assert not [d for d in _diag(rep, "W210") if "holes" in d["message"]]
    text = CHIPS.format(count=3, primer="1 - bare", paint="1 - bare.dilate(0.003)").replace(
        "height=add(thickness=0.02)),", "height=add(thickness=0.02), small=True),").replace(
        "height=add(thickness=0.03)),", "height=add(thickness=0.03), small=True),")
    rep = _stats(tmp_path, capsys, text)
    assert not [d for d in _diag(rep, "W210") if "holes" in d["message"]]


def test_w214_names_the_layer_that_hides_a_primer_and_the_swap(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, CHIPS.format(count=400, primer="1 - bare.dilate(0.003)", paint="1 - bare"))
    w = _diag(rep, "W214")
    assert len(w) == 1 and w[0]["data"]["layer"] == "primer" and w[0]["data"]["by"] == "paint"
    assert "only its height" in w[0]["message"]
    assert "swap" in w[0]["hint"] and ".dilate(...)" in w[0]["hint"]
    # the right order: a primer ring shows, no W214
    rep = _stats(tmp_path, capsys, CHIPS.format(count=400, primer="1 - bare", paint="1 - bare.dilate(0.003)"))
    assert not _diag(rep, "W214")


def test_no_w214_for_height_only_or_multiply_layers_above(tmp_path, capsys):
    text = """
spots = fbm(freq=8, seed=2).smoothstep(0.5, 0.6)
base = surface(albedo="#808080", roughness=0.8)
material(relief=0.01, base=base, layers=[
    layer("stain", surface(albedo="#604020"), mask=spots),
    layer("relief", surface(height=fbm(freq=16, seed=3)), height=replace(level=0, scale=1)),
    layer("dirt", surface(albedo="#c0b8a8"), mask=1.0, blend_albedo="multiply"),
])
"""
    rep = _stats(tmp_path, capsys, text)
    assert not _diag(rep, "W214")


# --------------------------------------------------------------------------- W278 (check time)


def _check(tmp_path, capsys, text):
    p = _write(tmp_path, text)
    main(["check", str(p), "--json"])
    return json.loads(capsys.readouterr().out)


PARITY = """
t = tiles(count={count}, gap=0.004, align="edge")
material(base=surface(albedo=mix("#c8c8c0", "#5a5a58", t.parity), height=t.height){tile}, tile_size=3.0)
"""


@pytest.mark.parametrize("count,tile,odd", [((5, 5), "", ["across", "down"]), ((6, 5), "", ["down"]),
                                            ((5, 5), ', tile="x"', ["across"]), ((6, 5), ', tile="x"', [])])
def test_w278_parity_with_an_odd_count(tmp_path, capsys, count, tile, odd):
    rep = _check(tmp_path, capsys, PARITY.format(count=count, tile=tile))
    w = [d for d in rep["diagnostics"] if d["code"] == "W278"]
    if not odd:
        assert not w
        return
    assert len(w) == 1 and w[0]["data"]["odd"] == odd
    assert "doubled" in w[0]["message"] and "tile_size 6 m" in w[0]["hint"]


def test_no_w278_without_parity(tmp_path, capsys):
    rep = _check(tmp_path, capsys, "t = tiles(count=(5, 5))\nmaterial(base=surface(albedo=\"#808080\", height=t.height))\n")
    assert not [d for d in rep["diagnostics"] if d["code"] == "W278"]


# --------------------------------------------------------------------------- W235

GROUT = """
t = tiles(count=(10, 10), gap=0.003, bevel=0.003, align="edge", seed=1)
glaze = surface(albedo="#e9e8e3", roughness=0.1, height=t.height)
grout = surface(albedo="#b9b5ac", roughness=0.9, height={grout})
material(relief=0.004, tile_size=1.0{tile}, base=glaze, layers=[
    layer("grout", grout, height=height_max(level=0)),
])
"""


def test_w235_grout_as_deep_as_wide(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, GROUT.format(grout=0.25, tile=""), size=256)
    w = _diag(rep, "W235")
    assert len(w) == 1
    d = w[0]["data"]
    assert d["fill"] == "grout" and abs(d["depth_mm"] - 3.0) < 0.3 and abs(d["width_mm"] - 3.0) < 1e-6
    assert "3 mm deep and 3 mm wide" in w[0]["message"]
    assert "height_max(level=0.7" in w[0]["hint"] and "mm per raw unit" in w[0]["hint"]


def test_no_w235_for_shallow_grout_open_gaps_or_no_tile_size(tmp_path, capsys):
    assert not _diag(_stats(tmp_path, capsys, GROUT.format(grout=0.7, tile=""), size=256), "W235")
    open_gaps = GROUT.format(grout=0.25, tile="").replace(
        'layer("grout", grout, height=height_max(level=0)),', 'layer("grout", grout, mask=t.edge),')
    assert not _diag(_stats(tmp_path, capsys, open_gaps, size=256), "W235")
    no_size = GROUT.format(grout=0.25, tile="").replace(", tile_size=1.0", "")
    assert not _diag(_stats(tmp_path, capsys, no_size, size=256), "W235")


# --------------------------------------------------------------------------- dark albedo note, colour per layer

DARK = """
specks = fbm(freq=24, seed=1).threshold(0.6)
rock = surface(albedo=mix("#8a8580", "#2e2a28", specks), roughness=0.8)
streak = fbm(freq=6, seed=2).smoothstep(0.4, 0.6)
material(base=rock, layers=[
    layer("moss", surface(albedo="#4a5226", roughness=0.9), mask=fbm(freq=5, seed=3).threshold(0.7)),
    layer("streaks", surface(albedo="#77716a", roughness=0.7), mask=streak, blend_albedo="multiply"),
])
"""


def test_stats_note_on_dark_albedo_names_the_multiply(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, DARK, size=128)
    notes = rep.get("notes") or []
    assert len(notes) == 1 and notes[0].startswith("dark albedo: under 0.02 linear")
    assert "'streaks' on" in notes[0] and "factor about" in notes[0]
    assert not _diag(rep, "W250")      # a note, not a warning


def test_stats_colour_per_layer(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, DARK, size=128)
    cols = {L["name"]: L.get("colour") for L in rep["layers"]}
    assert cols["base"] and cols["moss"] and cols["streaks"]
    r, g, b = (int(cols["moss"][i:i + 2], 16) for i in (1, 3, 5))
    assert g > r > b                   # the moss green where moss is on top
    text = DARK.replace("#2e2a28", "#6e6a68").replace("#77716a", "#e0dcd8")
    assert not _stats(tmp_path, capsys, text, size=128).get("notes")


def test_sheet_json_carries_the_dark_note(tmp_path, capsys):
    p = _write(tmp_path, DARK)
    out = tmp_path / "s.png"
    assert main(["sheet", str(p), "--size", "128", "-o", str(out), "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert any(n.startswith("dark albedo") for n in rep["notes"])


# ---- E205 with real sizes

def _e205(text):
    from patina.lang.interp import compile_recipe

    return [d for d in compile_recipe(text).diagnostics if d.code == "W205"]


def test_e205_length_in_mm_with_tile_size():
    (d,) = _e205('c = colonies(grain=0.06).out\nmaterial(base=surface(height=c), tile_size=3)')
    assert "(180 mm on the 3 m tile)" in d.message
    assert "3 mm to 150 mm" in d.hint
    assert d.data["metres"] == pytest.approx(0.18)


def test_e205_scatter_size_is_a_radius():
    (d,) = _e205('s = scatter(size=0.0008).out\nmaterial(base=surface(height=s), tile_size=3)')
    assert "2.4 mm on the 3 m tile; a radius, 4.8 mm across" in d.message
    assert "one texel at 512 px is 5.86 mm" in d.hint


def test_e205_fbm_cap_says_how_to_go_finer():
    (d,) = _e205('n = fbm(freq=400)\nmaterial(base=surface(height=n), tile_size=3)')
    assert "cells of 7.5 mm on the 3 m tile" in d.message
    assert "octaves" in d.hint and "value_noise" in d.hint and "second" in d.hint
    (d,) = _e205('n = fbm(freq=400)\nmaterial(base=surface(height=n))')   # no tile_size: no mm
    assert "mm" not in d.message and "octaves" in d.hint


def test_e205_without_tile_size_unchanged():
    (d,) = _e205('b = perlin().blur(sigma=0.5)\nmaterial(base=surface(height=b))')
    assert d.message == "blur(): sigma = 0.5 is outside 0 to 0.25: 0.25 is used"
    assert d.hint == "use a value from 0 to 0.25"


# ---- colonies(cover=) asked / got

COLONIES = '''j = tiles(count=(6, 12), gap=0.004).edge
c = colonies(j, cover=0.9, amount={amount}, size=0.01, follow=0.9)
material(base=surface(albedo="#808080"), layers=[layer("m", surface(albedo="#305020"), mask=c.mask)])
'''


def _stats_notes(tmp_path, text, capsys):
    f = tmp_path / "c.pat"
    f.write_text(text)
    assert main(["stats", str(f), "--size", "128", "--json"]) == 0
    return json.loads(capsys.readouterr().out).get("notes", [])


def test_colonies_cover_note_with_density(tmp_path, capsys):
    notes = _stats_notes(tmp_path, COLONIES.format(amount=0.7), capsys)
    (n,) = [x for x in notes if x.startswith("colonies")]
    assert "share of the density's mean" in n and "it got" in n and "cannot grow" not in n


def test_colonies_cover_note_when_short(tmp_path, capsys):
    notes = _stats_notes(tmp_path, COLONIES.format(amount=0.1), capsys)
    (n,) = [x for x in notes if x.startswith("colonies")]
    assert "cannot grow that far" in n and "amount=0.5" in n


def test_colonies_without_cover_no_note(tmp_path, capsys):
    notes = _stats_notes(tmp_path, COLONIES.format(amount=0.7).replace("cover=0.9, ", ""), capsys)
    assert not [x for x in notes if x.startswith("colonies")]


# ---- thin stamps: cover depends on the render size

NEEDLES = '''n = scatter(shape="line", count=4000, size=0.016, scale=(0.6, 1), aspect={aspect}, seed=1)
material(base=surface(albedo="#808080"), layers=[
    layer("needles", surface(albedo="#5a3a20"), mask=n.smoothstep(0.2, 0.3))])
'''


def test_thin_stamp_note(tmp_path, capsys):
    notes = _stats_notes(tmp_path, NEEDLES.format(aspect=0.035), capsys)
    (n,) = [x for x in notes if x.startswith("scatter")]
    assert "texels wide at 128 px" in n and "'needles'" in n and "--size 2048" in n


def test_wide_stamps_no_note(tmp_path, capsys):
    notes = _stats_notes(tmp_path, NEEDLES.format(aspect=0.6), capsys)
    assert not [x for x in notes if x.startswith("scatter")]


# ---- asset seams: a flat channel gives no ratio to ~0 (it was 251433 on a flat-colour asset)

FLAT_ASSET = '''body = box(size=(0.6, 0.3, 0.21), anchor="bottom_center", bevel=0.004, segments=2, material="paint")
prop = mesh(parts=[body], uv=atlas(resolution=128, padding=4))
N = split_vec3(prop.normal_ws)
material(base=surface(albedo="#6a6a50", roughness=0.6), layers=[
    layer("top", surface(albedo="#c0c0c0", metallic=1, roughness=0.3), mask=N.z.smoothstep(0.55, 0.9))])
'''


def test_flat_asset_seams_read_as_steps(tmp_path, capsys):
    f = tmp_path / "flat.asset"
    f.write_text(FLAT_ASSET)
    assert main(["stats", str(f)]) == 0
    out = capsys.readouterr().out
    line = next(x for x in out.splitlines() if x.startswith("seams"))
    assert "metallic flat, step 1 at cuts" in line
    import re
    assert all(float(v) < 1000 for v in re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])", line.split("):", 1)[1]))


def test_seam_ratio_floored():
    from patina.tex.seams import UNIT_FLOOR

    assert UNIT_FLOOR > 1e-3
