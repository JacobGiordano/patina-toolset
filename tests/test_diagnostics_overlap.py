"""Diagnostics: W212 only when most of a layer is really overwritten, W213 for a
small layer that shows but is too faint to see, and warning text in `sheet --crop` sheets."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from patina.cli import main


@pytest.fixture(autouse=True)
def _device(monkeypatch, gpu_spec):
    monkeypatch.setenv("PATINA_DEVICE", gpu_spec)


def _write(tmp_path: Path, text: str, name="r.pat") -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def _stats(tmp_path, capsys, text, size=128):
    p = _write(tmp_path, text)
    assert main(["stats", str(p), "--size", str(size), "--json"]) == 0
    return json.loads(capsys.readouterr().out)


def _diag(rep, code):
    return [d for d in rep["diagnostics"] if d["code"] == code]


# --------------------------------------------------------------------------- W212 / W213

BASE = """
seed = 1
spots = scatter(shape="disc", size=0.03, density=0.08, seed=4).levels(0.5, 0.6)
base = surface(albedo="#d0d0c8", roughness=0.6)
mark = surface(albedo="{mark}", roughness=0.6)
top = surface(albedo="#555555", roughness=0.6)
material(base=base, layers=[
    layer("marks", mark, mask=spots * {alpha}, small=True),
    {top}
])
"""


def test_w212_when_a_later_layer_covers_it(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, BASE.format(mark="#402010", alpha=1.0,
                                                top='layer("paint", top, mask=1.0),'))
    w = _diag(rep, "W212")
    assert w and w[0]["data"]["hidden_pct"] > 90
    assert "overwritten" in w[0]["message"]
    assert not _diag(rep, "W213")


def test_no_w212_for_a_small_visible_layer(tmp_path, capsys):
    # A small layer that nothing covers: small coverage alone is no reason to warn.
    rep = _stats(tmp_path, capsys, BASE.format(mark="#402010", alpha=1.0, top=""))
    assert not _diag(rep, "W212") and not _diag(rep, "W213")


def test_no_w212_when_only_part_is_covered(tmp_path, capsys):
    # The cover is a disc over about a fifth of the tile: most of the marks still show.
    rep = _stats(tmp_path, capsys, BASE.format(
        mark="#402010", alpha=1.0, top='layer("paint", top, mask=gradient(mode="radial", radius=0.25).threshold(0.01)),'))
    assert not _diag(rep, "W212")


def test_w213_for_a_faint_small_layer(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, BASE.format(mark="#c8c8c0", alpha=0.3, top=""))
    w = _diag(rep, "W213")
    assert w, rep["diagnostics"]
    assert "too faint" in w[0]["message"] and w[0]["hint"]
    assert not _diag(rep, "W212")


# --------------------------------------------------------------------------- sheet --crop shows warning text


def test_crop_sheet_draws_the_warning_text(tmp_path, capsys, monkeypatch):
    import patina.preview.sheet as SH

    drawn = []
    real = SH._compose

    def spy(gpu_img, titles, lines, width, grid_h):
        img, wrapped = real(gpu_img, titles, lines, width, grid_h)
        drawn.extend(t for t, _ in wrapped)
        return img, wrapped

    monkeypatch.setattr(SH, "_compose", spy)
    p = _write(tmp_path, BASE.format(mark="#402010", alpha=1.0, top='layer("paint", top, mask=1.0),'))
    assert main(["sheet", str(p), "--size", "128", "--crop", "0,0,64", "-o", str(tmp_path / "c.png")]) == 0
    capsys.readouterr()
    text = " ".join(drawn)
    assert "W212" in text and "overwritten" in text, drawn
    assert "1 warning" not in text


# --------------------------------------------------------------------------- W275, W276, W277

RANGE = """
seed = 1
soft = fbm(freq=4, seed=2).levels(0.3, 0.7) * 0.6 + 0.2 * value_noise(freq=8, seed=3)
dots = scatter(shape="disc", count=400, size=0.01, density={dens}, seed=4)
tint = mix("#806040", "#a08060", soft.smoothstep(0.85, 0.95))
material(base=surface(albedo=tint, roughness=0.7), layers=[
    layer("dots", surface(albedo="#302010", roughness=0.9), mask=dots),
])
"""


def test_w275_density_range_above_its_input(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, RANGE.format(dens="soft.levels(0.7, 0.95)"), size=256)
    w = [d for d in _diag(rep, "W275") if "0.7..0.95" in d["message"]]
    assert w and w[0]["data"]["side"] == "above" and w[0]["data"]["input_max"] < 0.82
    assert "auto_levels" in w[0]["hint"]
    # the colour curve with the same mistake is a tone choice: not reported
    assert not [d for d in _diag(rep, "W275") if "0.85..0.95" in d["message"]]


def test_w275_quiet_when_the_range_fits(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, RANGE.format(dens="soft.levels(0.2, 0.6)"), size=256)
    assert not _diag(rep, "W275")


def test_w275_range_below_the_input_is_full(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, RANGE.format(dens="(soft + 0.5).threshold(0.4)"), size=256)
    w = _diag(rep, "W275")
    assert w and w[0]["data"]["side"] == "below" and "full everywhere" in w[0]["message"]


LINES = """
seed = 1
w = worley(scale={scale}, seed=4)
line = 1 - w.border.smoothstep(0, {cut})
material(base=surface(albedo=mix("#c0b0a0", "#202020", line), roughness=0.7))
"""


def test_w276_thin_worley_border(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, LINES.format(scale=90, cut=0.06), size=512)
    w = _diag(rep, "W276")
    assert w and abs(w[0]["data"]["texels"] - 0.06 / 90 * 512) < 0.01
    assert "smoothstep(0, 0.18)" in w[0]["hint"]


@pytest.mark.parametrize("scale, cut, size", [(90, 0.2, 512),    # wide enough
                                              (90, 0.06, 256),    # small preview: not reported
                                              (300, 0.06, 512)])  # cells under 4 texels: grit
def test_w276_quiet(tmp_path, capsys, scale, cut, size):
    rep = _stats(tmp_path, capsys, LINES.format(scale=scale, cut=cut), size=size)
    assert not _diag(rep, "W276")


STRETCH = """
cells = worley(scale={scale}, stretch={stretch}, seed=1)
material(base=surface(albedo=mix("#806040", "#a08060", cells.edge), roughness=0.7))
"""


def _check(tmp_path, capsys, text):
    p = _write(tmp_path, text)
    main(["check", str(p), "--json"])
    return json.loads(capsys.readouterr().out)


def test_w277_stretch_rounds_to_two_rows(tmp_path, capsys):
    rep = _check(tmp_path, capsys, STRETCH.format(scale=7, stretch=3))
    w = [d for d in rep["diagnostics"] if d["code"] == "W277"]
    assert w and w[0]["data"]["rows"] == 2 and w[0]["data"]["real_stretch"] == 3.5
    assert "scale=9" in w[0]["hint"]


@pytest.mark.parametrize("scale, stretch", [(6, 2), (8, 3), (12, 3), (8, 1)])
def test_w277_quiet(tmp_path, capsys, scale, stretch):
    rep = _check(tmp_path, capsys, STRETCH.format(scale=scale, stretch=stretch))
    assert not [d for d in rep["diagnostics"] if d["code"] == "W277"]


# --------------------------------------------------------------------------- tile_size=(across, down)

WALL = """
wall = surface(albedo=mix("#a0a0a0", "#c0c0c0", fbm(freq=4, seed=1)), roughness=0.7)
material(base=wall, tile="x", tile_size={ts})
"""


def test_tile_size_pair_readouts(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, WALL.format(ts="(2.0, 2.5)"), size=512)
    assert rep["tile_size"] == [2.0, 2.5]
    assert rep["texel_mm"] == pytest.approx(3.9062, abs=1e-3)
    assert rep["texel_mm_down"] == pytest.approx(4.8828, abs=1e-3)
    p = _write(tmp_path, WALL.format(ts="(2.0, 2.5)"))
    assert main(["stats", str(p), "--size", "512"]) == 0
    text = capsys.readouterr().out
    assert "2 m across x 2.5 m down" in text and "4.88 mm down" in text and "1.25x" in text


def test_tile_size_pair_equal_is_a_number_and_ir_unchanged(tmp_path, capsys):
    from patina.lang import compile_recipe

    a = compile_recipe(WALL.format(ts="(2.0, 2.0)"), file="a.pat")
    b = compile_recipe(WALL.format(ts="2.0"), file="a.pat")
    assert a.ir_hash == b.ir_hash
    rep = _stats(tmp_path, capsys, WALL.format(ts="(2.0, 2.0)"))
    assert rep["tile_size"] == 2.0 and "texel_mm_down" not in rep


@pytest.mark.parametrize("ts", ["(2.0, 0)", "(2.0, 2.5, 3.0)", '"big"'])
def test_tile_size_pair_bad(tmp_path, capsys, ts):
    p = _write(tmp_path, WALL.format(ts=ts))
    assert main(["check", str(p)]) == 1
    c = capsys.readouterr()
    assert "tile_size" in c.out + c.err


def test_units_down(tmp_path, capsys):
    p = _write(tmp_path, WALL.format(ts="(2.0, 2.5)"))
    assert main(["units", str(p), "50cm", "--json"]) == 0
    row = json.loads(capsys.readouterr().out)["rows"][0]
    assert row["fraction"] == pytest.approx(0.25) and row["fraction_down"] == pytest.approx(0.2)
    assert row["repeats_down"] == 5
    assert main(["units", "--tile", "2,2.5", "50cm"]) == 0
    assert "down: 0.2 of the height" in capsys.readouterr().out


# --------------------------------------------------------------------------- stats: where small layers landed

SPOTS = """
p = points(positions=[(0.2, 0.3), (0.7, 0.6), (0.45, 0.85)], size=0.02, scale=(1, 1))
material(base=surface(albedo="#808080", roughness=0.6), layers=[
    layer("marks", surface(albedo="#202020", roughness=0.6), mask=p, small=True),
])
"""


def test_stats_lists_spots_of_small_layers(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, SPOTS, size=256)
    L = next(x for x in rep["layers"] if x["name"] == "marks")
    sp = L["spots"]
    assert sp["count"] == 3
    got = sorted((s["x"], s["y"]) for s in sp["largest"])
    want = sorted((round(x * 256), round(y * 256)) for x, y in [(0.2, 0.3), (0.7, 0.6), (0.45, 0.85)])
    for (gx, gy), (wx, wy) in zip(got, want):
        assert abs(gx - wx) <= 1 and abs(gy - wy) <= 1
    n, x, y, w = sp["crop"]
    assert n == 512 and w == 256 and 0 <= x <= 256 and 0 <= y <= 256
    s0 = sp["largest"][0]
    assert x <= 2 * s0["x"] <= x + w and y <= 2 * s0["y"] <= y + w
    p = _write(tmp_path, SPOTS)
    assert main(["stats", str(p), "--size", "256"]) == 0
    assert "3 spots" in capsys.readouterr().out


def test_stats_no_spots_for_large_layers(tmp_path, capsys):
    rep = _stats(tmp_path, capsys, SPOTS.replace("size=0.02", "size=0.2"), size=128)
    L = next(x for x in rep["layers"] if x["name"] == "marks")
    assert "spots" not in L
