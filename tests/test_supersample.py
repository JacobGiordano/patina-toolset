"""Supersampled renders (``evaluate(..., supersample=k)``) against answers known from outside: the derivative of a wave, the area of a
disc, a scan's own texels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from patina.core.evaluator import EvaluationError, evaluate, get_evaluator
from patina.lang import compile_recipe

ROOT = Path(__file__).resolve().parents[1]


def _doc(text, material=True):
    r = compile_recipe(text, "<t>", require_material=material)
    assert r.ok, [str(d) for d in r.diagnostics]
    return r.ir


def _ev(text, n, k=1, outputs=None, **kw):
    return evaluate(_doc(text, outputs is None or "albedo" in outputs or "normal" in outputs), size=(n, n), supersample=k, outputs=outputs, **kw)


@pytest.mark.parametrize("k", [1, 2, 4])
def test_fine_waves_keep_their_slope(k):
    """A wave 4 texels long: the mean slope of a texel is the rise from its left to its right side. A render does not know the height
    at the sides; it takes the mean of the two texel centres there, which are 45 / k degrees of the wave away, so it finds
    cos(45 / k) of the rise: 71 % directly, 92 % and 98 % supersampled."""
    n, waves, relief = 128, 32, 0.0004
    nx = _ev(f"material(base=surface(height=waves(freq=({waves}, 0))), relief={relief})\n", n, k, ["normal"]).fields["normal"][0, :, 0]
    side = np.arange(n + 1) / n * waves * 2 * np.pi + np.pi / 4          # the wave peaks an eighth of a cycle in
    true = -relief * n * 0.5 * (np.sin(side[1:]) - np.sin(side[:-1]))
    assert (nx * true).sum() / (true * true).sum() == pytest.approx(np.cos(np.pi / 4 / k), abs=0.003)
    assert np.corrcoef(nx, true)[0, 1] > 0.999


def test_a_texel_holds_its_share_of_a_shape():
    n, r = 64, 0.13
    recipe = f'd = threshold(gradient(mode="radial", center=(0.5, 0.5), radius={2 * r}), 0.5)\n'
    s = (np.arange(n * 32) + 0.5) / (n * 32) - 0.5
    share = (s[:, None] ** 2 + s[None, :] ** 2 < r * r).reshape(n, 32, n, 32).mean((1, 3))
    err = {k: np.abs(_ev(recipe, n, k, ["d"]).fields["d"] - share).max() for k in (1, 4)}
    assert err[4] < 0.1 < err[1], err


def test_statistics_come_from_the_full_render():
    text = (ROOT / "tests" / "data" / "painted_metal.pat").read_text()
    big, res = _ev(text, 256), _ev(text, 128, 2)
    assert res.material == big.material
    assert res.stats["supersample"] == 2 and all(f.shape[:2] == (128, 128) for f in res.fields.values())
    assert res.types == big.types


def test_any_value_can_be_asked_for():
    """Recipe values, layer masks and states: the mean of the larger render, directions of length 1."""
    doc = _doc((ROOT / "tests" / "data" / "painted_metal.pat").read_text())
    names = ["grunge", "scuffs", "edges@paint", "layer:rust.alpha", "layer:rust.mask", "layer:rust.albedo", "base.roughness", "height",
             "layer:rust.normal"]
    big = evaluate(doc, size=(128, 128), outputs=names).fields
    small = evaluate(doc, size=(64, 64), outputs=names, supersample=2).fields
    assert list(small) == names
    np.testing.assert_allclose(np.linalg.norm(small.pop("layer:rust.normal")[..., :3], axis=-1), 1, atol=1e-5)
    for n, v in small.items():
        np.testing.assert_allclose(v, big[n].reshape(64, 2, 64, 2, *big[n].shape[2:]).mean((1, 3)), atol=2e-6, err_msg=n)


def test_ids_are_picked_never_mixed():
    recipe = "c = fractures(scale=6, seed=3)\n"
    big, small = (_ev(recipe, n, k, ["n0.id"]).fields["n0.id"] for n, k in ((256, 1), (64, 4)))
    assert big.dtype == small.dtype == np.uint32 and small.shape == (64, 64) and len(np.unique(big)) > 3
    b = big.reshape(64, 4, 64, 4).swapaxes(1, 2).reshape(64, 64, 16)
    most = (b[..., None] == b[..., None, :]).sum(-1).max(-1)
    assert ((b == small[..., None]).sum(-1) == most).all()


@pytest.fixture
def scans(tmp_path, monkeypatch):
    from patina.tex import scan as S

    S.write_synthetic_scan(tmp_path / "Made_Up", size=256)
    monkeypatch.setenv(S.ROOT_ENV, str(tmp_path))
    S.CACHE.clear()
    yield tmp_path
    S.CACHE.clear()


def test_a_scan_at_its_own_size_is_not_softened(scans):
    recipe = 's = scan("Made_Up")\nmaterial(base=s, relief=s.relief, tile_size=1.0)\n'
    one, two = _ev(recipe, 256), _ev(recipe, 256, 2)
    for ch in ("albedo", "ao"):
        if ch == "albedo":
            np.testing.assert_allclose(two.fields[ch], one.fields[ch], atol=2e-5)
    np.testing.assert_allclose(two.fields["normal"][..., :2], one.fields["normal"][..., :2], atol=0.05)
    r = np.std(two.fields["normal"][..., 0]) / np.std(one.fields["normal"][..., 0])
    assert r == pytest.approx(1, abs=0.02)
    assert not [w for w in two.warnings if w["code"] == "W290"]        # 512 render texels over 256, but shown one to one


def test_wrong_factors_and_sizes_are_refused():
    ev = get_evaluator()[0]
    for k in (0, 3, 16, True, "2"):
        with pytest.raises(EvaluationError, match="supersample"):
            _ev("a = fbm(freq=4)\n", 32, k, ["a"])
    most = int(ev.device.limits["max-texture-dimension-2d"])
    with pytest.raises(EvaluationError) as e:
        _ev("a = fbm(freq=4)\n", most // 2, 4, ["a"])
    assert e.value.diagnostics[0]["code"] == "E505" and "supersample x2" in e.value.diagnostics[0]["hint"]


def test_exports_are_supersampled_and_say_so(tmp_path, capsys):
    from patina.cli import main
    from patina.export import default_supersample, export_material_full
    from patina.export.png import read_png

    text = "h = waves(freq=(4, 0))\nmaterial(base=surface(albedo=\"#808080\", roughness=h, height=h), relief=0.0001)\n"
    assert [default_supersample(n) for n in (256, 2048, 4096, 8192)] == [2, 2, 2, 1]
    maps = {}
    for k in (None, 1, 2):
        r = export_material_full(text, tmp_path / str(k), 32, supersample=k)
        maps[k] = read_png(next(f.path for f in r.files if f.channel == "height"))
        assert json.loads((tmp_path / str(k) / "export.json").read_text())["settings"]["supersample"] == (k or 2)
    assert np.array_equal(maps[None], maps[2]) and not np.array_equal(maps[1], maps[2])
    (tmp_path / "r.pat").write_text(text)
    assert main(["export", str(tmp_path / "r.pat"), "-o", str(tmp_path / "cli"), "--size", "32"]) == 0
    assert "supersampled x2" in capsys.readouterr().out
    assert main(["export", str(tmp_path / "r.pat"), "-o", str(tmp_path / "cli1"), "--size", "32", "--supersample", "1"]) == 0
    assert "not supersampled" in capsys.readouterr().out


def test_an_asset_says_it_cannot(tmp_path, capsys):
    from patina.cli import main

    (tmp_path / "a.asset").write_text("b = box()\nprop = mesh(parts=[b])\n")
    assert main(["sheet", str(tmp_path / "a.asset"), "--supersample", "2"]) != 0
    assert "--supersample" in capsys.readouterr().err
