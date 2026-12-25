"""scan(...): scanned surface sets as material sources (patina/tex/scan.py, docs/language.md).

Every test builds its own made-up scan sets in a temporary root (write_synthetic_scan): nothing
here reads the user's licensed scans, except the tests at the end, which skip when
reference/quixel is absent.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
from PIL import Image

from patina import cli
from patina.core.evaluator import EvaluationError, evaluate
from patina.lang import compile_recipe
from patina.tex import scan as S
from patina.tex.reference.normal_from_height import slope


@pytest.fixture()
def root(tmp_path, monkeypatch):
    r = tmp_path / "scans"
    # as real sets are: the height map uses part of the grey range, and asset.json is wrong about the depth
    S.write_synthetic_scan(r / "Syn_Bricks", size=128, area=(1.0, 1.0), height_m=0.02, stated_m=0.05, grey=(0.2, 0.8))
    S.write_synthetic_scan(r / "Syn_Tall", size=128, area=(1.0, 2.0), height_m=0.01)
    monkeypatch.setenv(S.ROOT_ENV, str(r))
    S.CACHE.clear()
    yield r
    S.CACHE.clear()


def compile_ok(text):
    res = compile_recipe(text, "<test>")
    errs = [d for d in res.diagnostics if d.is_error]
    assert not errs, [(d.code, d.message) for d in errs]
    return res


def codes(text):
    return [d.code for d in compile_recipe(text, "<test>").diagnostics]


def render(text, size, outputs):
    return evaluate(compile_ok(text).ir, size=(size, size), outputs=outputs)


def gl_normal_to_dx(path):
    n = np.asarray(Image.open(path), np.float64) / 255 * 2 - 1
    n[..., 1] *= -1
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip((a[..., :3] * b[..., :3]).sum(-1), -1, 1)))


# --------------------------------------------------------------------------- resolving and refusing


def test_resolve_reads_size_and_height(root):
    info = S.resolve("Syn_Tall", root)
    assert info.size_m == (1.0, 2.0) and info.height_m == pytest.approx(0.01, rel=0.03)
    assert info.pixels == (128, 128)
    assert S.list_sets(root) == ["Syn_Bricks", "Syn_Tall"]


def test_missing_set_suggests_close_names(root):
    with pytest.raises(S.ScanError) as e:
        S.resolve("Syn_Brick", root)
    assert e.value.code == "E218"
    assert e.value.data["suggestions"][0] == "Syn_Bricks"
    assert "did you mean 'Syn_Bricks'" in e.value.hint


@pytest.mark.parametrize("name", ["/etc", "../scans/Syn_Bricks", "Syn_Bricks/../Syn_Tall", "..", ".",
                                  "a\\b", "", ".hidden", "Syn Bricks"])
def test_names_that_are_paths_are_refused(root, name):
    with pytest.raises(S.ScanError) as e:
        S.resolve(name, root)
    assert e.value.code == "E219"


def test_symlinks_out_of_the_root_are_refused(root, tmp_path):
    outside = tmp_path / "elsewhere"
    S.write_synthetic_scan(outside / "Secret", size=32)
    (root / "Linked").symlink_to(outside / "Secret", target_is_directory=True)
    with pytest.raises(S.ScanError) as e:
        S.resolve("Linked", root)
    assert e.value.code == "E219"
    # a set whose single file is a link out of the root
    S.write_synthetic_scan(root / "OneLink", size=32)
    (root / "OneLink" / "roughness.png").unlink()
    (root / "OneLink" / "roughness.png").symlink_to(outside / "Secret" / "roughness.png")
    with pytest.raises(S.ScanError) as e:
        S.resolve("OneLink", root)
    assert e.value.code == "E219"


def test_missing_file_and_bad_metadata(root):
    S.write_synthetic_scan(root / "NoAo", size=32)
    (root / "NoAo" / "ao.png").unlink()
    with pytest.raises(S.ScanError) as e:
        S.resolve("NoAo", root)
    assert e.value.code == "E220" and "ao.png" in e.value.message
    S.write_synthetic_scan(root / "BadMeta", size=32)
    (root / "BadMeta" / "asset.json").write_text(json.dumps({"meta": [{"key": "height", "value": "0.01 m"}]}))
    with pytest.raises(S.ScanError) as e:
        S.resolve("BadMeta", root)
    assert e.value.code == "E220" and "scanArea" in e.value.message


def test_check_reports_scan_errors_at_the_name(root):
    res = compile_recipe('b = scan("Syn_Brickz")\nmaterial(base=b)\n', "<t>")
    d = [x for x in res.diagnostics if x.is_error]
    assert [x.code for x in d] == ["E218"] and d[0].span[:2] == (1, 10)
    assert "Syn_Bricks" in d[0].hint
    assert codes('b = scan("../x")\nmaterial(base=b)\n') == ["E219"]
    assert "E204" in codes('b = scan(3)\nmaterial(base=b)\n')
    assert "E213" in codes('b = scan("Syn_Bricks", repeat=2, tile=2)\nmaterial(base=b)\n')
    assert "E205" in codes('b = scan("Syn_Bricks", rotate=45)\nmaterial(base=b)\n')
    assert "E205" in codes('b = scan("Syn_Bricks", tile=1.5)\nmaterial(base=b)\n')
    assert "E205" in codes('b = scan("Syn_Bricks", unit="inch")\nmaterial(base=b)\n')
    assert "E211" in codes('b = scan("Syn_Bricks")\nx = b.colour\nmaterial(base=b)\n')


def test_stretched_repeat_warns(root):
    res = compile_recipe('b = scan("Syn_Tall", repeat=1)\nmaterial(base=b)\n', "<t>")
    assert [d.code for d in res.diagnostics] == ["W291"]
    assert codes('b = scan("Syn_Tall")\nmaterial(base=b)\n') == []


def test_scan_refused_in_asset_material(root):
    from patina.lang.atlas_interp import AtlasInterp
    from patina.lang.parser import parse
    from patina.core.registry import get_registry

    it = AtlasInterp(parse('s = scan("Syn_Bricks")\n', "<a>"), get_registry(), mesh_names=set())
    it.run()
    assert "E303" in [d.code for d in it.diags]


def test_render_time_errors_name_the_node(root):
    doc = compile_ok('b = scan("Syn_Bricks")\nmaterial(relief=b.relief, base=b)\n').ir
    (root / "Syn_Bricks" / "normal.png").unlink()
    with pytest.raises(EvaluationError) as e:
        evaluate(doc, size=(64, 64))
    d = e.value.diagnostics[0]
    assert d["code"] == "E220" and d["node"] == "n0"


# --------------------------------------------------------------------------- units and layout


def test_layout_repeat_tile_and_relief():
    assert S.default_repeat((1.0, 2.0)) == (2, 1)
    assert S.default_repeat((1.0, 2.0), 90) == (1, 2)
    assert S.default_repeat((2.0, 2.0)) == (1, 1)
    assert S.default_repeat((0.5, 2.0)) == (4, 1)
    assert S.repeat_for_tile((2.0, 2.0), 0, 4.0) == (2, 2)
    with pytest.raises(S.ScanError) as e:
        S.repeat_for_tile((2.0, 2.0), 0, 3.0)
    assert e.value.code == "E205" and "tile=2 or 4" in e.value.hint
    lay = S.layout((2.0, 2.0), 0.049, unit="cm")
    assert lay.relief == pytest.approx(0.01 / 2.0) and lay.depth == pytest.approx(4.9)
    lay = S.layout((2.0, 2.0), 0.049, tile=4.0, unit="mm")
    assert lay.repeat == (2, 2) and lay.relief == pytest.approx(0.001 / 4.0) and lay.depth == pytest.approx(49)


def test_numbers_and_height_units(root):
    text = ('b = scan("Syn_Bricks", unit="mm")\nr = b.relief\nt = b.tile\nd = b.depth\n'
            'h = b.height\nmaterial(relief=b.relief, base=b)\n')
    res = compile_ok(text)
    mat = next(n for n in res.ir["nodes"] if n["type"] == "material")
    assert mat["params"]["relief"] == pytest.approx(0.001 / 1.0)
    out = evaluate(res.ir, size=(128, 128), outputs=["h"]).fields["h"]
    disp = np.asarray(Image.open(root / "Syn_Bricks" / "displacement.png"), np.float64)
    assert out.min() == 0                                                     # the lowest point of the scan
    assert out.max() == pytest.approx(20.0, rel=0.03)                         # its real 20 mm, not the stated 50, nor 0.6 x 50
    np.testing.assert_allclose(out, (disp - disp.min()) / (disp.max() - disp.min()) * out.max(), atol=1e-4)


def test_procedural_layer_in_the_same_units(root):
    """A layer of 5 mm added everywhere raises the scan height by exactly 5 height units."""
    text = ('b = scan("Syn_Bricks", unit="mm")\n'
            'material(relief=b.relief, base=b, layers=[\n'
            '    layer("dust", surface(albedo="#888888"), height=add(thickness=5))])\n')
    r = render(text, 128, ["base.height", "layer:dust.height"])
    np.testing.assert_allclose(r.fields["layer:dust.height"] - r.fields["base.height"], 5.0, atol=1e-5)


# --------------------------------------------------------------------------- sampling


def _write_set(folder, disp, albedo=None, area=(1.0, 1.0), height="0.01 m"):
    folder.mkdir(parents=True, exist_ok=True)
    n = disp.shape[0]
    g = (np.clip(disp, 0, 1) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(g, "L").save(folder / "displacement.png")
    Image.fromarray(g, "L").save(folder / "roughness.png")
    Image.fromarray(g, "L").save(folder / "ao.png")
    a = albedo if albedo is not None else np.stack([g] * 3, -1)
    Image.fromarray(a, "RGB").save(folder / "albedo.png")
    Image.fromarray(np.full((n, n, 3), (128, 128, 255), np.uint8), "RGB").save(folder / "normal.png")
    (folder / "asset.json").write_text(json.dumps({"meta": [
        {"key": "scanArea", "value": f"{area[0]:g}x{area[1]:g} m"}, {"key": "height", "value": height}]}))


def test_downsampling_does_not_alias(tmp_path):
    """A 1-texel checker (all energy at the source's Nyquist frequency) downsampled 8x averages to
    flat grey (point sampling gives all black: the wrong mean). Stripes at 460 cycles per tile,
    far above the 64 a 128 px render can hold, fold to a visible 52-cycle pattern under point
    sampling and vanish under the filter. A low frequency keeps its amplitude."""
    n = 1024
    y, x = np.mgrid[0:n, 0:n]
    checker = ((x + y) % 2).astype(np.float32)
    _write_set(tmp_path / "Checker", checker)
    info = S.resolve("Checker", tmp_path)
    out, _ = S.sample(info, 128, repeat=(1, 1), outputs=["roughness"])
    r = out["roughness"][0]
    assert abs(float(r.mean()) - 0.5) < 0.01
    assert float(r.std()) < 0.01, "high frequency leaked through (aliasing)"
    assert float(checker[::8, ::8].mean()) == 0.0    # what point sampling would show
    fine = (0.5 + 0.5 * np.sin(2 * np.pi * 460 * (x + 0.5) / n)).astype(np.float32)
    _write_set(tmp_path / "Fine", fine)
    out, _ = S.sample(S.resolve("Fine", tmp_path), 128, repeat=(1, 1), outputs=["roughness"])
    assert float(out["roughness"][0].std()) < 0.01
    assert float(fine[4::8, 4::8].std()) > 0.3       # point sampling: a strong false pattern
    low = (0.5 + 0.4 * np.sin(2 * np.pi * 4 * (x + 0.5) / n)).astype(np.float32)
    _write_set(tmp_path / "Low", low)
    out, _ = S.sample(S.resolve("Low", tmp_path), 128, repeat=(1, 1), outputs=["roughness"])
    r = out["roughness"][0]
    assert 0.38 < (r.max() - r.min()) / 2 < 0.41


def test_sampling_wraps_and_repeats(tmp_path):
    n = 64
    rng = np.random.default_rng(3)
    a = rng.random((n, n)).astype(np.float32)
    _write_set(tmp_path / "R", a)
    info = S.resolve("R", tmp_path)
    one, _ = S.sample(info, 64, repeat=(1, 1), outputs=["roughness"])
    q = np.round(np.clip(a, 0, 1) * 255) / 255
    np.testing.assert_allclose(one["roughness"][0], q, atol=1e-6)          # native size: exact
    two, _ = S.sample(info, 128, repeat=(2, 2), outputs=["roughness"])
    np.testing.assert_allclose(two["roughness"][0][:64, :64], q, atol=1e-6)
    np.testing.assert_allclose(two["roughness"][0][64:, 64:], q, atol=1e-6)
    sh, _ = S.sample(info, 64, repeat=(1, 1), offset=(0.25, 0.5), outputs=["roughness"])
    np.testing.assert_allclose(sh["roughness"][0], np.roll(q, (32, 16), axis=(0, 1)), atol=1e-6)
    # downsampled with a filter, the wrap edge looks like any other column
    half, _ = S.sample(info, 32, repeat=(1, 1), outputs=["roughness"])
    h = half["roughness"][0].astype(np.float64)
    steps = np.abs(np.diff(np.concatenate([h, h[:, :1]], axis=1), axis=1)).mean(axis=0)
    assert steps[-1] < 2.0 * steps[:-1].mean()


def test_rotation_turns_maps_and_slopes(root):
    info = S.resolve("Syn_Bricks", root)
    a0, _ = S.sample(info, 128, repeat=(1, 1), outputs=["albedo", "height", "normal"])
    a1, _ = S.sample(info, 128, repeat=(1, 1), rotate=90, outputs=["albedo", "height", "normal"])
    np.testing.assert_allclose(a1["albedo"][0], np.rot90(a0["albedo"][0], -1), atol=1e-6)   # clockwise
    np.testing.assert_allclose(a1["height"][0], np.rot90(a0["height"][0], -1), atol=1e-6)
    # the turned normal still agrees with the slope of the turned height
    for o in (a0, a1):
        H = o["height"][0].astype(np.float64)
        gx = (np.roll(H, -1, 1) - np.roll(H, 1, 1))
        gy = (np.roll(H, -1, 0) - np.roll(H, 1, 0))
        n = o["normal"][0]
        assert np.corrcoef(-gx.ravel(), n[..., 0].ravel())[0, 1] > 0.8
        assert np.corrcoef(-gy.ravel(), n[..., 1].ravel())[0, 1] > 0.8


def test_sixteen_bit_maps(tmp_path):
    S.write_synthetic_scan(tmp_path / "Deep", size=64, bits=16)
    (tmp_path / "Deep" / S.HEIGHT_FILE).write_text('{"depth_m": 0.02}')
    info = S.resolve("Deep", tmp_path)
    out, _ = S.sample(info, 64, repeat=(1, 1), outputs=["height"])
    assert out["height"][0].min() == 0 and out["height"][0].max() == pytest.approx(2.0, abs=1e-3)
    assert len(np.unique(out["height"][0])) > 256      # more than 8-bit steps


def test_magnified_scan_warns(root):
    doc = compile_ok('b = scan("Syn_Bricks")\nmaterial(relief=b.relief, base=b)\n').ir
    r = evaluate(doc, size=(512, 512), outputs=["albedo"])
    assert [w["code"] for w in r.warnings] == ["W290"] and r.warnings[0]["node"] == "n0"
    r = evaluate(doc, size=(128, 128), outputs=["albedo"])
    assert not [w for w in r.warnings if w["code"] == "W290"]


def test_cache_reuses_and_notices_changes(root, monkeypatch):
    info = S.resolve("Syn_Bricks", root)
    a, _ = S.sample(info, 64, repeat=(1, 1))
    hits = S.CACHE.info()["hits"]
    b, _ = S.sample(info, 64, repeat=(1, 1))
    assert b is a and S.CACHE.info()["hits"] == hits + 1
    # a changed file is a new stamp: a fresh decode
    f = root / "Syn_Bricks" / "roughness.png"
    Image.fromarray(np.full((128, 128), 7, np.uint8), "L").save(f)
    os.utime(f, ns=(1, 1))
    c, _ = S.sample(S.resolve("Syn_Bricks", root), 64, repeat=(1, 1))
    assert c is not a and float(c["roughness"][0].mean()) == pytest.approx(7 / 255, abs=1e-6)
    # the budget bounds the memory: with 0 MB nothing is kept
    monkeypatch.setenv(S.CACHE_ENV, "0")
    S.CACHE.clear()
    S.sample(info, 64, repeat=(1, 1))
    assert S.CACHE.info()["bytes"] == 0
    monkeypatch.setenv(S.CACHE_ENV, "1")
    S.CACHE.put(("x",), object(), 600_000)
    S.CACHE.put(("y",), object(), 600_000)
    assert S.CACHE.info()["entries"] == 1 and S.CACHE.info()["bytes"] <= 1 << 20


# --------------------------------------------------------------------------- the stack


PASS = 'b = scan("Syn_Bricks")\nmaterial(relief=b.relief, base=b)\n'


def test_pass_through_looks_like_the_scan(root):
    r = render(PASS, 128, ["albedo", "roughness", "normal", "metallic"])
    alb = np.asarray(Image.open(root / "Syn_Bricks" / "albedo.png"), np.float64) / 255
    np.testing.assert_allclose(r.fields["albedo"][..., :3], S.srgb_to_linear(alb), atol=1e-6)
    rough = np.asarray(Image.open(root / "Syn_Bricks" / "roughness.png"), np.float64) / 255
    np.testing.assert_allclose(r.fields["roughness"], rough, atol=1e-6)
    assert float(np.abs(r.fields["metallic"]).max()) == 0.0
    ang = angle_deg(r.fields["normal"], gl_normal_to_dx(root / "Syn_Bricks" / "normal.png"))
    assert ang.mean() < 0.05 and np.percentile(ang, 99) < 0.2


def test_material_normal_matches_reference(root):
    """The stack's normal (GPU or lavapipe) against numpy: height slope plus detail."""
    doc = compile_ok(PASS).ir
    r = evaluate(doc, size=(128, 128), outputs=["normal", "n0.height", "n0.detail"])
    H, D = r.fields["n0.height"], r.fields["n0.detail"]
    gx, gy = slope(H)
    rel = np.float32(0.01 / 1.0)
    v = np.stack([-rel * (gx * 128 + D[..., 0]), -rel * (gy * 128 + D[..., 1]), np.ones_like(gx)], -1)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    np.testing.assert_allclose(r.fields["normal"][..., :3], v, atol=2e-6)


def test_material_record_marks_detail(root):
    r = render(PASS, 64, None)
    assert r.material["normal"]["detail"] is True
    r = render('material(base=surface(height=fbm(freq=3)))\n', 64, None)
    assert "detail" not in r.material["normal"]


def test_covering_layer_removes_the_scan_detail(root):
    """Snow over everything (height_max far above the bricks): flat normal, no scan detail left;
    a colour-only layer keeps it."""
    text = ('b = scan("Syn_Bricks")\nsnow = surface(albedo="#f0f0f0", roughness=0.6)\n'
            'material(relief=b.relief, base=b, layers=[\n'
            '    layer("tint", surface(albedo="#ffffff"), blend_albedo="multiply"),\n'
            '    layer("snow", snow, height=height_max(level=10)),\n])\n')
    r = render(text, 128, ["normal", "layer:tint.normal", "layer:tint.detail", "layer:snow.detail"])
    assert float(np.abs(r.fields["layer:snow.detail"]).max()) == 0.0
    np.testing.assert_allclose(r.fields["normal"][..., 2], 1.0, atol=1e-6)
    ang = angle_deg(r.fields["layer:tint.normal"], gl_normal_to_dx(root / "Syn_Bricks" / "normal.png"))
    assert ang.mean() < 0.05


def test_partial_cover_blends_detail_by_alpha(root):
    text = ('b = scan("Syn_Bricks")\n'
            'material(relief=b.relief, base=b, layers=[\n'
            '    layer("half", surface(albedo="#ffffff"), mask=0.25, height=add(thickness=0))])\n')
    r = render(text, 64, ["base.detail", "layer:half.detail"])
    np.testing.assert_allclose(r.fields["layer:half.detail"], 0.75 * r.fields["base.detail"], rtol=1e-5, atol=1e-5)


def test_scan_as_a_layer_over_a_procedural_base(root):
    text = ('b = scan("Syn_Bricks")\nground = surface(albedo="#404040", height=fbm(freq=3, seed=1))\n'
            'material(relief=b.relief, base=ground, layers=[layer("bricks", b, mask=0.5, height=replace())])\n')
    r = render(text, 64, ["layer:bricks.detail", "n0.detail", "normal"])
    np.testing.assert_allclose(r.fields["layer:bricks.detail"], 0.5 * r.fields["n0.detail"], rtol=1e-5, atol=1e-5)
    assert np.isfinite(r.fields["normal"]).all()


def test_scan_fields_build_masks(root):
    text = ('b = scan("Syn_Bricks")\nup = (0 - b.normal_y).smoothstep(0.05, 0.3)\n'
            'top = (b.height / b.depth).smoothstep(0.6, 0.9)\nlow_ao = 1 - b.ao\nlum = grayscale(b.albedo)\n'
            'material(relief=b.relief, base=b, layers=[\n'
            '    layer("snow", surface(albedo="#eeeeee"), mask=up * top, height=add(thickness=0.3)),\n'
            '    layer("dirt", surface(albedo="#605040"), mask=low_ao * lum, blend_albedo="multiply")])\n')
    r = render(text, 128, ["layer:snow.alpha", "albedo"])
    cov = float(r.fields["layer:snow.alpha"].mean())
    assert 0.01 < cov < 0.5


def test_same_scan_twice_is_one_upload(root):
    doc = compile_ok('a = scan("Syn_Bricks")\nb = scan("Syn_Bricks", offset=(0.5, 0))\n'
                     'material(relief=a.relief, base=a, layers=[layer("b", b, mask=0.5)])\n').ir
    scans = [n for n in doc["nodes"] if n["type"] == "scan"]
    assert len(scans) == 2 and scans[0]["params"]["offset"] != scans[1]["params"]["offset"]
    r = evaluate(doc, size=(64, 64), outputs=["albedo"])
    assert np.isfinite(r.fields["albedo"]).all()


def test_cli_describe_lists_sets(root, capsys):
    assert cli.main(["--scan-root", str(root), "describe", "scan"]) == 0
    out = capsys.readouterr().out
    assert "Syn_Tall" in out and "default repeat (2, 1)" in out and str(root) in out


def test_cli_scan_root_option(root, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv(S.ROOT_ENV)
    p = tmp_path / "r.pat"
    p.write_text(PASS)
    assert cli.main(["check", str(p), "--scan-root", str(root)]) == 0
    assert os.environ[S.ROOT_ENV] == str(root.resolve())


# --------------------------------------------------------------------------- the user's real sets


REAL = S.scan_root()
REAL_SET = "Brick_Modern_vhjmeaf"
needs_real = pytest.mark.skipif(not (REAL / REAL_SET).is_dir() or os.environ.get(S.ROOT_ENV) is not None,
                                reason="the user's scan sets (reference/quixel) are not here")


@needs_real
def test_real_set_pass_through(monkeypatch):
    """A real Megascans set through a pass-through material at its own resolution: albedo and
    roughness are the scan's maps, the normal is the scan's normal map (to float rounding); at a
    quarter of the size the albedo stays within 0.01 of a box-filtered copy."""
    monkeypatch.setenv(S.ROOT_ENV, str(REAL))
    text = f'b = scan("{REAL_SET}")\nmaterial(relief=b.relief, base=b)\n'
    px = S.resolve(REAL_SET, REAL).pixels[0]
    r = render(text, px, ["albedo", "roughness", "normal"])
    alb = S.srgb_to_linear(np.asarray(Image.open(REAL / REAL_SET / "albedo.png"), np.float32) / 255)
    assert float(np.abs(r.fields["albedo"][..., :3] - alb).max()) < 1e-5
    rough = np.asarray(Image.open(REAL / REAL_SET / "roughness.png"), np.float32) / 255
    assert float(np.abs(r.fields["roughness"] - rough).max()) < 1e-5
    ang = angle_deg(r.fields["normal"], gl_normal_to_dx(REAL / REAL_SET / "normal.png"))
    assert ang.mean() < 0.05 and np.percentile(ang, 99) < 0.2
    q = px // 4
    r = render(text, q, ["albedo"])
    ref = alb.reshape(q, 4, q, 4, 3).mean((1, 3))
    assert float(np.abs(r.fields["albedo"][..., :3] - ref).mean()) < 0.01
