"""Preview: sheet layout, statistics, render-time warnings, inspect syntax, A/B."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from patina.cli import main
from patina.preview import gpu as G
from patina.preview import material as M
from patina.preview import sheet as SH
from patina.preview import stats as S

HERE = Path(__file__).parent
MAP_RECIPE = HERE / "recipes_preview" / "panels_map.pat"
MAP_ARGS = ["--map", "albedo=paint", "--map", "height=height", "--map", "roughness=rough",
            "--map", "metallic=metal", "--map", "ao=occl"]
N = 64
W = 512


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setenv("PATINA_DEVICE", "cpu")


def _write(tmp_path: Path, text: str, name="r.pat") -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def _dome(n=N, r=0.3):
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n - 0.5
    return np.sqrt(np.clip(r * r - x * x - y * y, 0, None)).astype(np.float32) / r


def _material(n=N, **over):
    h = _dome(n)
    ch = {"albedo": np.full((n, n, 3), 0.4, np.float32), "height": h,
          "roughness": np.full((n, n), 0.5, np.float32), "metallic": np.zeros((n, n), np.float32)}
    ch.update(over)
    return M.from_channels(ch, relief=0.02)


def _to_srgb(x):
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


# --------------------------------------------------------------------------- adapter


def test_normal_from_height_is_directx():
    """The top side of a dome has y < 0 (+Y down), its right side x > 0, z > 0 everywhere."""
    n = M.normal_from_height(_dome(), 0.05)
    assert np.allclose(np.linalg.norm(n, axis=-1), 1, atol=1e-5) and (n[..., 2] > 0).all()
    c = N // 2
    assert n[c - 10, c, 1] < -0.05 and n[c + 10, c, 1] > 0.05
    assert n[c, c + 10, 0] > 0.05 and n[c, c - 10, 0] < -0.05


def test_from_channels_defaults_and_normalised_height():
    pm = M.from_channels({"height": 2.0 + 3.0 * _dome()}, relief=0.01)
    assert pm.derived == {"albedo", "emissive", "roughness", "metallic", "ao", "normal"}
    assert pm.channels["height"].min() == 0 and pm.channels["height"].max() == 1
    lo, hi = 2.0, 2.0 + 3.0 * float(_dome().max())
    assert pm.height_range == pytest.approx((lo, hi)) and pm.depth == pytest.approx((hi - lo) * 0.01)
    assert pm.channels["albedo"].shape == (N, N, 3) and np.all(pm.channels["ao"] == 1)


def test_from_eval_reads_the_stack_record():
    """The stack's result shape (internals 10.3): normalised height + record."""

    class R:
        fields = {"albedo": np.ones((N, N, 4), np.float32) * 0.5,
                  "height": _dome(), "normal": np.dstack([np.zeros((N, N, 2)), np.ones((N, N)),
                                                          np.zeros((N, N))]).astype(np.float32)}
        types = {"albedo": "Color", "height": "Gray", "normal": "Vec3"}
        material = {"relief": 0.012, "height_range": [-0.2, 1.1], "depth": 1.3 * 0.012,
                    "layers": [{"name": "paint", "index": 0, "coverage": 63.2, "visible": 41.0,
                                "mask_mean": 70.1}]}

    doc = {"outputs": {"albedo": "n9.albedo", "height": "n9.height", "normal": "n9.normal"}}
    pm = M.from_eval(doc, R())
    assert pm.height_range == (-0.2, 1.1) and pm.depth == pytest.approx(0.0156)
    assert "normal" not in pm.derived and np.allclose(pm.channels["normal"][..., 2], 1)
    assert pm.layers[0].name == "paint" and pm.layers[0].coverage == 63.2


# --------------------------------------------------------------------------- statistics


def test_field_stats_match_numpy():
    rng = np.random.default_rng(3)
    a = rng.uniform(-0.2, 1.2, (N, N)).astype(np.float32)
    st = S.field_stats(a, "Gray")["components"][""]
    d = a.astype(np.float64)
    assert st["min"] == pytest.approx(d.min(), abs=1e-6) and st["max"] == pytest.approx(d.max(), abs=1e-6)
    assert st["mean"] == pytest.approx(d.mean(), abs=1e-6)
    p1, p50, p99 = np.percentile(d, [1, 50, 99])
    assert (st["p1"], st["p50"], st["p99"]) == pytest.approx((p1, p50, p99), abs=1e-6)
    assert st["clipped_low_pct"] == pytest.approx(100 * np.mean(d <= 1e-6), abs=1e-3)
    assert st["clipped_high_pct"] == pytest.approx(100 * np.mean(d >= 1 - 1e-6), abs=1e-3)
    assert st["outside_0_1_pct"] == pytest.approx(100 * np.mean((d < 0) | (d > 1)), abs=1e-3)
    c = rng.uniform(0, 1, (N, N, 4)).astype(np.float32)
    sc = S.field_stats(c, "Color")
    assert list(sc["components"]) == ["r", "g", "b"]
    assert sc["components"]["g"]["mean"] == pytest.approx(c[..., 1].mean(), abs=1e-6)
    v = S.field_stats(c, "Vec3")
    assert "clipped_low_pct" not in v["components"]["x"]
    ids = S.field_stats(np.array([[0, 1], [2, 2]], np.uint32), "Id")
    assert ids["distinct_ids"] == 3 and ids["zero_pct"] == 25.0


def test_histogram_counts():
    a = np.linspace(0, 1, 1600, dtype=np.float32).reshape(40, 40)
    h = S.histogram(a, bins=16)
    assert sum(h) == 1600 and h == [100] * 16


def test_delta_stats():
    a = np.zeros((N, N), np.float32)
    b = a.copy()
    b[: N // 4] = 0.2
    d = S.delta_stats(a, b, "roughness")
    assert d["mean_abs"] == pytest.approx(0.05, abs=1e-6) and d["max_abs"] == pytest.approx(0.2, abs=1e-6)
    assert d["changed_pct"] == pytest.approx(25.0)
    up = np.zeros((N, N, 3), np.float32)
    up[..., 2] = 1
    tilt = up.copy()
    tilt[..., 0] = 1
    tilt /= np.linalg.norm(tilt, axis=-1, keepdims=True)
    nd = S.delta_stats(up, tilt, "normal")
    assert nd["unit"] == "degrees" and nd["max_abs"] == pytest.approx(45.0, abs=1e-3)


# --------------------------------------------------------------------------- warnings


def _codes(pm):
    return [w["code"] for w in S.nonfinite_errors(pm) + S.material_warnings(pm)]


def test_sane_material_has_no_warnings():
    assert _codes(_material()) == []


def test_w220_clipped_albedo_and_roughness():
    alb = np.full((N, N, 3), 0.4, np.float32)
    alb[: N // 2] = 1.0
    assert _codes(_material(albedo=alb)).count("W220") == 1
    assert "W220" in _codes(_material(roughness=np.zeros((N, N), np.float32)))


def test_w240_metallic_in_between():
    assert "W240" in _codes(_material(metallic=np.full((N, N), 0.5, np.float32)))
    m = np.zeros((N, N), np.float32)
    m[: N // 2] = 1.0
    assert "W240" not in _codes(_material(metallic=m, albedo=np.full((N, N, 3), 0.6, np.float32)))


def test_w250_albedo_range():
    assert "W250" in _codes(_material(albedo=np.full((N, N, 3), 0.004, np.float32)))
    dark_metal = _material(metallic=np.ones((N, N), np.float32), albedo=np.full((N, N, 3), 0.05, np.float32))
    assert [w for w in S.material_warnings(dark_metal) if w["code"] == "W250"][0]["data"]["kind"] == "metal"


def test_w252_one_roughness_and_no_fine_relief():
    n = 256
    even = lambda v: np.full((n, n), v, np.float32)  # noqa: E731
    flat, dome = np.zeros((n, n), np.float32), _dome(n)
    for h, r, metal in ((flat, 0.5, 0), (dome, 0.5, 0), (flat, 0.03, 1)):       # a painted sheet, a soft bump, a mirror
        assert "W252" in _codes(_material(n, height=h, roughness=even(r), metallic=even(metal), albedo=np.full((n, n, 3), 0.6, np.float32)))
    x = (np.arange(n) + 0.5) / n
    grain = lambda deg: M.from_channels({"height": np.tile(0.5 + 0.5 * np.sin(2 * np.pi * 40 * x), (n, 1)).astype(np.float32),  # noqa: E731
                                         "roughness": even(0.5), "albedo": np.full((n, n, 3), 0.4, np.float32)},
                                        relief=np.tan(np.radians(deg)) / (np.pi * 40))      # 40 waves as steep as deg at most
    assert "W252" not in _codes(grain(4)) and "W252" in _codes(grain(0.5))
    varied = even(0.5) + 0.02 * np.sin(2 * np.pi * 3 * x).astype(np.float32)
    assert "W252" not in _codes(_material(n, height=dome, roughness=varied))


def test_w280_steep_normals_and_w281():
    steep = M.from_channels({"height": _dome()}, relief=2.0)
    assert "W280" in _codes(steep)
    pm = _material()
    pm.channels["normal"] = pm.channels["normal"] * 1.2
    assert "W281" in _codes(pm)


def test_nan_guard_is_an_error():
    pm = _material()
    pm.channels["roughness"][3, 3] = np.nan
    errs = S.nonfinite_errors(pm)
    assert errs[0]["code"] == "E501" and errs[0]["data"]["channel"] == "roughness"


def test_w260_through_the_node_warning_hook(tmp_path):
    from patina.core.evaluator import evaluate
    from patina.core.registry import get_registry
    from patina.lang import compile_file

    p = _write(tmp_path, "w = waves(angle=30, cycles=10)\nv = waves(freq=(3, 1))\n")
    res = compile_file(p, registry=get_registry())
    r = evaluate(res.ir, size=(N, N), outputs=["w", "v"])
    w260 = [w for w in r.warnings if w["code"] == "W260"]
    assert len(w260) == 1 and w260[0]["node"] == res.ir["names"]["w"].partition(".")[0]
    assert "freq=(" in w260[0]["hint"]


def test_plan_warn_rejects_error_codes():
    from patina.core.registry import Context, RegistryError, get_registry

    d = get_registry().lookup("waves")
    plan = d.plan(Context(size=(N, N), seed=0, wrap=True), d.full_params({}), set())
    with pytest.raises(RegistryError):
        plan.warn("E501", "no")


def test_resolved_output_types(tmp_path):
    from patina.core.evaluator import evaluate
    from patina.core.registry import get_registry
    from patina.lang import compile_file

    p = _write(tmp_path, 't = tiles()\nuv = t.uv\nc = const_color("#ff8800") * 0.5\ng = perlin() * 2\n')
    res = compile_file(p, registry=get_registry())
    r = evaluate(res.ir, size=(N, N), outputs=["uv", "c", "g", "t"])
    assert r.types == {"uv": "Vec2", "c": "Color", "g": "Gray", "t": "Gray"}


# --------------------------------------------------------------------------- sheet


def test_sheet_layout_is_deterministic():
    pm = _material()
    a = SH.render_sheet(pm, width=W, title="dome")
    b = SH.render_sheet(pm, width=W, title="dome")
    px = SH.panel_size(W)
    grid_h = SH.GAP + 3 * (px + SH.LABEL + SH.GAP)
    assert a.image.size == b.image.size and a.image.width == W and a.image.height > grid_h
    # pixels and text are identical except the timing line
    assert np.array_equal(np.asarray(a.image)[:grid_h], np.asarray(b.image)[:grid_h])
    assert [t for t in a.text.splitlines() if not t.startswith("Time:")] == \
        [t for t in b.text.splitlines() if not t.startswith("Time:")]
    assert a.report["panels"][:4] == ["Raking light from the upper left", "Raking light from the lower right",
                                      "Lit sphere", "Tiled 2 x 2 (look for seams)"]
    assert len(a.report["panels"]) == 10  # no emissive panel for a material that does not glow
    assert "No warnings." in a.text


def _crop(img: Image.Image, col: int, row: int) -> np.ndarray:
    px = SH.panel_size(img.width)
    x, y = SH._cell(col, row, px)
    return np.asarray(img)[y:y + px, x:x + px].astype(np.float64)


def test_channel_tiles_show_the_values():
    alb = np.full((N, N, 3), [0.2, 0.5, 0.05], np.float32)
    pm = _material(albedo=alb, roughness=np.full((N, N), 0.25, np.float32))
    img = SH.render_sheet(pm, width=W).image
    srgb = np.round(255 * _to_srgb(np.array([0.2, 0.5, 0.05])))
    assert np.abs(_crop(img, 0, 1).mean(axis=(0, 1)) - srgb).max() <= 1.0
    assert abs(_crop(img, 2, 1).mean() - 0.25 * 255) <= 1.0


def test_emissive_panel_only_when_glowing():
    em = np.zeros((N, N, 3), np.float32)
    em[:8] = 2.0
    sr = SH.render_sheet(_material(emissive=em), width=W)
    assert "Emissive (glow)" in sr.report["panels"]


def test_raking_lights_face_the_right_way():
    """A dome lit from the upper left is brighter on its upper-left flank than on its lower right,
    and the lower-right light does the opposite (+Y down convention end to end)."""
    img = SH.render_sheet(_material(), width=W).image
    px = SH.panel_size(W)
    q = px // 2
    off = int(px * 0.18)
    ul, lr = _crop(img, 0, 0), _crop(img, 1, 0)

    def lum(a, y, x):
        return a[y - 2:y + 3, x - 2:x + 3].mean()

    assert lum(ul, q - off, q - off) > lum(ul, q + off, q + off) + 20
    assert lum(lr, q + off, q + off) > lum(lr, q - off, q - off) + 20
    # a tall dome's shadow falls to the lower right under the upper-left light
    tall = M.from_channels({"albedo": np.full((N, N, 3), 0.4, np.float32), "height": _dome()}, relief=0.2)
    ul = _crop(SH.render_sheet(tall, width=W).image, 0, 0)
    far = int(px * 0.25)
    assert lum(ul, q + far, q + far) < lum(ul, q - far, q - far) - 20


def test_field_sheet_for_gray_and_color(tmp_path, capsys):
    g = _write(tmp_path, "grain = perlin(freq=8, seed=1)\n", "g.pat")
    assert main(["sheet", str(g), "--size", "64", "--width", "512", "-o", str(tmp_path / "g.png")]) == 0
    assert "Field 'grain' (Gray)" in capsys.readouterr().out
    assert Image.open(tmp_path / "g.png").width == 512
    c = _write(tmp_path, 'col = ramp(perlin(freq=4), ["#203040", "#c0a080"])\n', "c.pat")
    assert main(["sheet", str(c), "--size", "64", "--width", "512", "--json", "-o", str(tmp_path / "c.png")]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["kind"] == "field" and rep["stats"]["type"] == "Color" and len(rep["panels"]) == 2


def test_sheet_from_map_cli_json(tmp_path, capsys):
    out = tmp_path / "m.png"
    assert main(["sheet", str(MAP_RECIPE), "--size", "64", "--width", "512", "--json", "--profile",
                 "-o", str(out)] + MAP_ARGS) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["kind"] == "material" and rep["image"] == str(out) and out.is_file()
    assert set(rep["defaults"]) == {"emissive", "normal"}
    assert {"evaluate", "sheet", "png"} <= set(rep["timings_ms"])
    assert rep["stats"]["metallic"]["components"][""]["max"] == pytest.approx(1.0)
    assert rep["diagnostics"] == []


def test_sheet_evaluates_once(tmp_path, monkeypatch, capsys):
    import patina.core.evaluator as E

    calls = []
    real = E.evaluate

    def counting(*a, **k):
        calls.append(k.get("outputs"))
        return real(*a, **k)

    monkeypatch.setattr(E, "evaluate", counting)
    assert main(["sheet", str(MAP_RECIPE), "--size", "64", "--width", "512", "-o", str(tmp_path / "x.png")]
                + MAP_ARGS) == 0
    assert len(calls) == 1
    calls.clear()
    assert main(["sheet", str(MAP_RECIPE), "--size", "64", "--width", "512", "-o", str(tmp_path / "y.png"),
                 "--against", str(MAP_RECIPE)] + MAP_ARGS) == 0
    assert len(calls) == 2


def test_sheet_bad_map(capsys):
    assert main(["sheet", str(MAP_RECIPE), "--size", "64", "--map", "shiny=rough"]) == 1
    assert "E211" in capsys.readouterr().err
    assert main(["sheet", str(MAP_RECIPE), "--size", "64", "--map", "albedo=paitn"]) == 1
    assert "did you mean 'paint'" in capsys.readouterr().err


def test_sheet_warnings_show_in_readout(tmp_path, capsys):
    p = _write(tmp_path, "h = perlin(freq=4)\nm = const_gray(0.5)\n", "w.pat")
    assert main(["sheet", str(p), "--size", "64", "--width", "512", "--map", "height=h", "--map", "metallic=m",
                 "-o", str(tmp_path / "w.png")]) == 0
    assert "W240 metallic is between 0.1 and 0.9" in capsys.readouterr().out


# --------------------------------------------------------------------------- A/B


def test_ab_deltas_and_sheet():
    a = _material()
    b = _material(roughness=np.full((N, N), 0.6, np.float32))
    sr = SH.render_ab(a, b, width=W, title_a="a", title_b="b")
    d = sr.report["deltas"]
    assert d["roughness"]["mean_abs"] == pytest.approx(0.1, abs=1e-6)
    assert d["roughness"]["changed_pct"] == 100.0
    assert d["albedo"]["max_abs"] == 0 and d["normal"]["max_abs"] == 0
    assert len(sr.report["panels"]) == 20   # two rows per side (lit views + albedo; channels) + 4 diffs
    assert "A: roughness" in sr.report["panels"] and "B: metallic" in sr.report["panels"]
    assert "B: height" in sr.report["panels"]
    rough_diff = _crop(sr.image, 2, 4)  # uniform difference: full scale
    alb_diff = _crop(sr.image, 0, 4)    # no difference: black
    assert rough_diff.mean() > alb_diff.mean() + 50 and alb_diff.max() <= 10


def test_ab_cli_fields(tmp_path, capsys):
    a = _write(tmp_path, "x = perlin(freq=8, seed=1)\n", "a.pat")
    b = _write(tmp_path, "x = perlin(freq=8, seed=2)\n", "b.pat")
    assert main(["sheet", str(a), "--against", str(b), "--size", "64", "--width", "512", "--json",
                 "-o", str(tmp_path / "ab.png")]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["kind"] == "ab" and rep["deltas"]["field"]["mean_abs"] > 0.01
    assert main(["sheet", str(a), "--against", str(a), "--size", "64", "--width", "512", "--json",
                 "-o", str(tmp_path / "aa.png")]) == 0
    assert json.loads(capsys.readouterr().out)["deltas"]["field"]["max_abs"] == 0


# --------------------------------------------------------------------------- inspect


def test_inspect_json_and_types(tmp_path, capsys):
    p = _write(tmp_path, "t = tiles()\nuv = t.uv\ng = perlin()\n", "i.pat")
    assert main(["inspect", str(p), "uv", "g", "t.id", "--size", "64", "--json", "-o", str(tmp_path / "o")]) == 0
    rep = json.loads(capsys.readouterr().out)
    items = {i["name"]: i for i in rep["items"]}
    assert items["uv"]["type"] == "Vec2" and items["g"]["type"] == "Gray" and items["t.id"]["type"] == "Id"
    assert sum(items["g"]["histogram_0_1"]) == 64 * 64
    assert items["g"]["stats"]["components"][""]["p99"] <= 1
    assert Image.open(items["uv"]["image"]).mode == "RGB"


def test_inspect_text_names_the_type(tmp_path, capsys):
    p = _write(tmp_path, 'c = const_color("#336699")\n', "c.pat")
    assert main(["inspect", str(p), "c", "--size", "64", "-o", str(tmp_path / "o")]) == 0
    assert "type: Color" in capsys.readouterr().out


@pytest.mark.parametrize("spec", ["layer:paint", "layer:paint.shiny", "base.shiny"])
def test_inspect_layer_syntax_errors(tmp_path, capsys, spec):
    p = _write(tmp_path, "g = perlin()\n", "l.pat")
    assert main(["inspect", str(p), spec, "--size", "64"]) == 1
    err = capsys.readouterr().err
    assert "E211" in err and "Traceback" not in err


def test_inspect_layer_without_stack_or_material(tmp_path, capsys):
    p = _write(tmp_path, "g = perlin()\n", "l.pat")
    assert main(["inspect", str(p), "layer:paint.alpha", "--size", "64"]) == 1
    err = capsys.readouterr().err
    assert ("E209" if M.stack_available() else "E212") in err and "Traceback" not in err


def test_check_stack_target_finds_layers():
    doc = {"nodes": [{"id": "n1", "type": "layer", "params": {"name": "paint"}},
                     {"id": "n2", "type": "layer", "params": {"name": "rust"}},
                     {"id": "n3", "type": "material", "params": {}}]}
    if not M.stack_available():
        with pytest.raises(M.LayerRefError) as e:
            M.check_stack_target(doc, "layer:paint.mask")
        assert e.value.diag.code == "E212"
        return
    assert M.check_stack_target(doc, "layer:paint.mask") == "layer:paint.mask"
    assert M.check_stack_target(doc, "layer:rust.height") == "layer:rust.height"
    with pytest.raises(M.LayerRefError) as e:
        M.check_stack_target(doc, "layer:rsut.mask")
    assert e.value.diag.code == "E201" and "did you mean 'rust'" in e.value.diag.hint


def test_id_colours_match_cli():
    from patina.cli import to_image

    ids = np.array([[0, 1, 2, 300]], np.uint32)
    a = np.asarray(to_image(ids)).astype(np.float32) / 255
    assert np.allclose(G.id_colours(ids), a, atol=1e-6)


# --------------------------------------------------------------------------- full PBR sphere/plane + video


def test_sphere_uses_height_and_spin():
    """Sphere preview uses height (POM + self-shadowing) and rotates when spin != 0."""
    tall = _material(height=_dome())
    tall.depth = 0.08
    flat = _material(height=_dome())
    flat.depth = 0.0
    r = G.renderer()
    ts_tall = r.upload(*G.material_layers(tall))
    ts_flat = r.upload(*G.material_layers(flat))
    try:
        img_tall = r.render(128, 128, [G.Panel(0, 0, 128, ts_tall, mode=G.MODE_SPHERE,
                                               depth=tall.depth, shadows=True)]).image
        img_flat = r.render(128, 128, [G.Panel(0, 0, 128, ts_flat, mode=G.MODE_SPHERE,
                                               depth=0.0, shadows=True)]).image
        img_spin = r.render(128, 128, [G.Panel(0, 0, 128, ts_tall, mode=G.MODE_SPHERE,
                                               depth=tall.depth, shadows=True, spin=1.2)]).image
    finally:
        G.SheetRenderer.release(ts_tall, ts_flat)
    assert np.abs(img_tall.astype(float) - img_flat.astype(float)).mean() > 0.5
    assert np.abs(img_tall.astype(float) - img_spin.astype(float)).mean() > 0.5


def test_sphere_vertical_lighting_not_inverted():
    """A dome centred at uv=(0.5, 0.5) on the sphere equator must be lit on its top flank under a
    light from above (catching any V-axis flip / inverted normal Y bug)."""
    pm = M.from_channels({"albedo": np.full((N, N, 3), 0.4, np.float32), "height": _dome(N, r=0.22)},
                         relief=0.05)
    r = G.renderer()
    ts = r.upload(*G.material_layers(pm))
    try:
        top_lit = r.render(128, 128, [G.Panel(0, 0, 128, ts, mode=G.MODE_SPHERE,
                                              light=(0.0, -0.75, 0.66), ambient=0.0, depth=pm.depth,
                                              shadows=True)]).image.astype(float)
        bot_lit = r.render(128, 128, [G.Panel(0, 0, 128, ts, mode=G.MODE_SPHERE,
                                              light=(0.0, 0.75, 0.66), ambient=0.0, depth=pm.depth,
                                              shadows=True)]).image.astype(float)
    finally:
        G.SheetRenderer.release(ts)
    c = 64
    # Compare upper flank vs lower flank of the dome near the equator
    assert top_lit[c - 10:c - 4, c - 4:c + 4, :3].mean() > top_lit[c + 4:c + 10, c - 4:c + 4, :3].mean() + 15
    assert bot_lit[c + 4:c + 10, c - 4:c + 4, :3].mean() > bot_lit[c - 10:c - 4, c - 4:c + 4, :3].mean() + 15


def _panel(height, depth, *, light, mode=G.MODE_LIT, ao=None, ambient=0.0):
    """One panel of a rough grey surface whose normals say "level", in grey 0..255: only shadows and outlines show the height."""
    n = height.shape[0]
    over = {} if ao is None else {"ao": np.full((n, n), ao, np.float32)}
    pm = _material(n, albedo=np.full((n, n, 3), 0.5, np.float32), roughness=np.ones((n, n), np.float32), height=height,
                   normal=np.dstack([np.zeros((n, n, 2)), np.ones((n, n))]).astype(np.float32), **over)
    r = G.renderer()
    ts = r.upload(*G.material_layers(pm))
    try:
        return r.render(n, n, [G.Panel(0, 0, n, ts, mode=mode, light=light, intensity=1.5, ambient=ambient, depth=depth,
                                       shadows=True, ss=1)]).image[..., 0].astype(int)
    finally:
        r.release(ts)


@pytest.mark.parametrize("mode", [G.MODE_LIT, G.MODE_SPHERE])
def test_ao_does_not_dim_direct_light(mode):
    """Level ground in full sun is as bright with a dark ao map as without: what blocks the sun is drawn as a shadow."""
    level = np.zeros((64, 64), np.float32)
    dark, bright = (_panel(level, 0.0, light=(0.0, 0.0, 1.0), mode=mode, ao=ao)[32, 32] for ao in (0.3, 1.0))
    assert bright > 60 and abs(dark - bright) <= 1
    dark, bright = (_panel(level, 0.0, light=(0.0, 0.0, 1.0), mode=mode, ao=ao, ambient=1.0)[32, 32] for ao in (0.3, 1.0))
    assert dark < bright - 10           # the light of the surroundings does get less


@pytest.mark.parametrize("depth", [0.05, 0.2, 0.4])
def test_shadow_is_as_long_as_the_block_is_high(depth):
    """Under a sun at 45 degrees a block throws a shadow as long as it is high, also when that is far more than a quarter tile."""
    n = 256
    h = np.zeros((n, n), np.float32)
    h[100:156, 40:60] = 1.0
    row = _panel(h, depth, light=(-1.0, 0.0, 1.0))[128]
    shadow = int((row[60:] < 0.75 * row[20]).sum())
    assert depth * n - 8 <= shadow <= depth * n + 1, (shadow, depth * n)


@pytest.mark.parametrize("depth", [0.03, 0.1, 0.3])
def test_sphere_relief_is_in_proportion(depth):
    """Two tiles go once around the ball, so a tile is pi radii wide: a ridge at its left and right edge stands out by
    depth * pi of the radius, whatever the depth, and still fits the panel."""
    n = 256
    h = np.zeros((n, n), np.float32)
    h[112:144] = 1.0                    # a belt around the equator; everything else is the ball itself
    seen = _panel(h, depth, light=(0.0, 0.0, 1.0), mode=G.MODE_SPHERE, ambient=1.0) > 3
    belt, ball = np.nonzero(seen[n // 2])[0], np.nonzero(seen[:, n // 2])[0]
    wide, tall = belt[-1] - belt[0] + 1, ball[-1] - ball[0] + 1
    assert 0 < belt[0] and belt[-1] < n - 1
    assert wide / tall == pytest.approx(1.0 + np.pi * depth, rel=0.03)


def test_opacity_panel_and_compositing():
    """Opacity < 1 composites over a checkerboard in plane/sphere and adds the Opacity panel."""
    op = np.full((N, N), 0.35, np.float32)
    pm_trans = _material(opacity=op)
    pm_opaque = _material()
    sr_t = SH.render_sheet(pm_trans, width=W)
    sr_o = SH.render_sheet(pm_opaque, width=W)
    assert "Opacity" in sr_t.report["panels"]
    assert "Opacity" not in sr_o.report["panels"]
    assert np.abs(_crop(sr_t.image, 0, 0) - _crop(sr_o.image, 0, 0)).mean() > 5.0
    assert np.abs(_crop(sr_t.image, 2, 0) - _crop(sr_o.image, 2, 0)).mean() > 5.0


def test_video_cli_and_sheet_video(tmp_path, capsys):
    """`patina video` and `patina sheet --video` write valid MP4 files for sphere and plane."""
    import shutil

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    out_dir = tmp_path / "vids"
    assert main(["video", str(MAP_RECIPE), "--size", "64", "--px", "64", "--frames", "6", "--fps", "10",
                 "--ss", "1", "-o", str(out_dir), "--json"] + MAP_ARGS) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["ok"] is True and set(rep["videos"]) == {"sphere", "plane"}
    for p in rep["videos"].values():
        b = Path(p).read_bytes()
        assert len(b) > 200 and b[4:8] == b"ftyp"

    sheet_out = tmp_path / "s" / "m.sheet.png"
    assert main(["sheet", str(MAP_RECIPE), "--size", "64", "--width", "512", "--video",
                 "--video-px", "64", "--frames", "4", "--fps", "10", "--json",
                 "-o", str(sheet_out)] + MAP_ARGS) == 0
    srep = json.loads(capsys.readouterr().out)
    assert set(srep["videos"]) == {"sphere", "plane"}
    for p in srep["videos"].values():
        assert Path(p).is_file() and Path(p).stat().st_size > 200


def test_hdri_ibl_atlas_and_rgbe_loader(tmp_path):
    """Default studio IBL atlas and Radiance .hdr loader produce valid 6-level float32 atlases."""
    from patina.preview import hdri as H

    atlas = H.build_ibl_atlas(None)
    assert atlas.shape == (H.ENV_H * H.ENV_LEVELS, H.ENV_W, 4)
    assert np.isfinite(atlas).all() and atlas[..., :3].min() >= 0.0
    # Write a minimal uncompressed Radiance .hdr (4x2) and verify load + prefilter
    hdr = tmp_path / "mini.hdr"
    header = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 4\n"
    px = bytes([128, 128, 128, 128]) * 8
    hdr.write_bytes(header + px)
    loaded = H.load_hdr(hdr)
    assert loaded.shape == (2, 4, 3) and np.allclose(loaded, 0.5, atol=0.01)
    custom = H.build_ibl_atlas(hdr)
    assert custom.shape == atlas.shape and np.isfinite(custom).all()


def test_pbr_white_furnace_energy_conservation(tmp_path):
    """Under a uniform 1.0 HDRI (no direct light, ambient=1), a white dielectric or metal sphere
    must stay energy-conserving (uniform, never > ACES(1.0) + tolerance, never dark)."""
    hdr = tmp_path / "white1.hdr"
    hdr.write_bytes(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 4\n" + bytes([128, 128, 128, 129]) * 8)
    r = G.renderer()
    for met, rv in ((0.0, 0.95), (0.0, 0.10), (1.0, 0.05), (1.0, 0.80)):
        pm = M.from_channels({
            "albedo": np.ones((N, N, 3), np.float32),
            "roughness": np.full((N, N), rv, np.float32),
            "metallic": np.full((N, N), met, np.float32),
        })
        ts = r.upload(*G.material_layers(pm))
        try:
            img = r.render(128, 128, [G.Panel(0, 0, 128, ts, mode=G.MODE_SPHERE,
                                              intensity=0.0, ambient=1.0, shadows=False)],
                           hdri=str(hdr)).image[..., :3].astype(float)
        finally:
            G.SheetRenderer.release(ts)
        c = 64
        center = img[c - 12:c + 12, c - 12:c + 12].mean()
        edge = img[c - 44:c - 38, c - 6:c + 6].mean()
        # Stephen Hill ACES(1.0) in sRGB is ~206/255; Kulla-Conty keeps all roughnesses & metals exact
        assert 200.0 <= center <= 212.0 and 200.0 <= edge <= 212.0 and abs(center - edge) <= 2.0
