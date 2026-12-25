"""Tests for project-wide art style profiles (`patina style`)."""

from __future__ import annotations

import json

import pytest

from patina.cli import main


def test_style_list_show_init_and_check(tmp_path, capsys, monkeypatch):
    # list built-in styles
    assert main(["style", "list", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    ids = {x["id"] for x in info["builtin"]}
    assert {"fallout4_rtx", "photoreal_modern", "stylized_painterly"} <= ids

    # show fallout4_rtx
    assert main(["style", "show", "fallout4_rtx", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["ok"] is True and shown["style"]["id"] == "fallout4_rtx"

    # init patina.style.json into tmp project dir
    monkeypatch.chdir(tmp_path)
    assert main(["style", "init", "fallout4_rtx"]) == 0
    capsys.readouterr()
    assert (tmp_path / "patina.style.json").is_file()

    # glossy neon flat recipe MUST fail fallout4_rtx guardrails (glossy + oversaturated + flat normal)
    bad = tmp_path / "bad_plastic.pat"
    bad.write_text(
        'base = surface(albedo="#ff1010", roughness=0.20, height=0.5)\n'
        'material(base=base, relief=0.01)\n',
        encoding="utf-8",
    )
    assert main(["style", "check", str(bad), "--size", "128", "--json"]) == 0
    chk_bad = json.loads(capsys.readouterr().out)
    assert chk_bad["ok"] is False
    joined = " | ".join(chk_bad["flags"])
    assert "oversaturated" in joined
    assert "too glossy" in joined
    assert "flat/plastic" in joined

    # muted matte rough stone recipe MUST pass fallout4_rtx guardrails
    good = tmp_path / "good_stone.pat"
    good.write_text(
        'n = fbm(freq=24, octaves=4, gain=0.7, seed=1)\n'
        'base = surface(albedo=mix("#4a4e46", "#8c9184", n), roughness=0.86, height=n)\n'
        'material(base=base, relief=0.025)\n',
        encoding="utf-8",
    )
    assert main(["style", "check", str(good), "--size", "128", "--json"]) == 0
    chk_good = json.loads(capsys.readouterr().out)
    assert chk_good["ok"] is True, f"unexpected flags: {chk_good['flags']}"


def test_relief_is_read_as_strong_as_it_is(tmp_path, capsys, monkeypatch):
    """A wave of 64 ridges whose steepest slope is 0.1, rendered. By hand, at 512 pixels (8 per ridge): differences between neighbours
    show 90 % of a slope that short, and the finest relief is what four 1-2-1 blurs take away, 1 - 0.854 ** 4 = 47 % of it. As a spread
    that is 0.1 * 0.900 * 0.469 / sqrt(2) = 0.030. It was read as twice that, and differently at every size."""
    monkeypatch.setenv("PATINA_DEVICE", "cpu")
    pat = tmp_path / "ridges.pat"
    pat.write_text('w = waves(freq=(64, 0))\n'
                   'material(base=surface(albedo="#808080", roughness=0.8, height=w), relief=0.0004974)\n')
    seen = {}
    for size in (512, 1024):
        assert main(["style", "check", str(pat), "--style", "fallout4_rtx", "--size", str(size), "--json"]) == 0
        seen[size] = json.loads(capsys.readouterr().out)["metrics"]["normal_hp_std"]
    assert seen[512] == pytest.approx(0.0299, rel=0.03)
    assert seen[1024] == pytest.approx(seen[512], rel=0.08)          # 1024 loses less of the slope to its smaller differences
