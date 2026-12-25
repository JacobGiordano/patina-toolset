"""Reading maps the way a texture artist does (patina/preview/study.py, study_report.py): a wall with one fault put into it on purpose has to
be told apart from the wall without it by that fault, and the same wall laid anew has to pass for the same wall."""

import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

from patina.preview import study as S
from patina.preview import study_report as R

N, TILE = 512, 1.0                # 1 m: a pixel is 2 mm
BRICK, MORTAR = np.array([0.25, 0.135, 0.105]), np.array([0.185, 0.175, 0.155])


def noise(freq, seed, octaves=1, gain=0.6):
    out, rng = np.zeros((N, N)), np.random.default_rng(seed)
    r = np.sqrt(S._freq(N)) * N
    for o in range(octaves):
        f = np.fft.rfft2(rng.standard_normal((N, N))) * np.exp(-(((r - freq * 2 ** o) / (0.4 * freq * 2 ** o)) ** 2))
        x = np.fft.irfft2(f, s=(N, N))
        out += x / x.std() * gain ** o
    return out / out.std()


def wall(seed=1, flat=False, hard=False, blurred=False, loose=False, even=False, one_colour=False, stains=False, bands=False):
    """Bricks 128 x 64 px with joints of 20 px. The joint sinks as a U of 1.6 mm, the colours run into each other over 6 px, the mortar is
    darker beside the bricks, and the highest spots of the bricks are darker."""
    y, x = np.mgrid[0:N, 0:N].astype(float)
    y, x = y + 2.0 * noise(11, seed), x + 2.0 * noise(11, seed + 1)
    row = np.floor(y / 64) % 8
    fx, fy = (x + 64 * (row % 2)) % 128, y % 64
    d = 10 - np.minimum(np.minimum(fx, 128 - fx), np.minimum(fy, 64 - fy))           # pixels into the joint, below 0: into the brick
    u = np.clip(d / 10, 0, 1)
    which = (row * 4 + np.floor((x + 64 * (row % 2)) / 128) % 4).astype(int) % 32
    own = np.random.default_rng(seed + 2).normal(0, 1, 32)[which] * (0 if even else 1)
    grain, other = noise(24, seed + 3, 4, 0.8), noise(24, seed + 4, 4, 0.8)
    if blurred:
        grain, other = (S.blur(g.astype(np.float32), 3.0) for g in (grain, other))
    face = 1 - np.clip(d + 0.5, 0, 1)
    height = np.where(d > 0, -1.6 * (np.ones_like(u) if flat else np.sin(0.5 * np.pi * u)), 0.5 * own) + (0.1 if one_colour else 0.2) * grain + (1.2 * noise(3, seed + 5) if one_colour else 0)
    t = np.clip(d + 0.5, 0, 1) if hard else np.clip((d + 3) / 6, 0, 1)
    light = 1 + 0.10 * own * face - 0.07 * (other if loose else grain) * face + 0.05 * other * (1 - face) - 0.10 * (1 - np.clip(d / 6, 0, 1)) * (d > 0)
    base = MORTAR if one_colour else BRICK
    rgb = (base + (MORTAR - base) * t[..., None]) * light[..., None]
    if stains:
        rgb = rgb * (1 + 0.10 * noise(5, seed + 6))[..., None]
    if bands:
        rgb = rgb * (1 + 0.10 * np.repeat(noise(5, seed + 7)[:, :1], N, 1))[..., None]
    rough = np.where(one_colour, 0.85, 0.82 + 0.05 * t) + 0.004 * other
    lo, hi = height.min(), height.max()
    return {"albedo": rgb.astype(np.float32), "rough": rough.astype(np.float32), "height": ((height - lo) / (hi - lo)).astype(np.float32),
            "depth": float(hi - lo) / 1000 / TILE}


@pytest.fixture(scope="module")
def good():
    return S.study(wall(), TILE)


def found(good, **fault):
    return R.compare(good, S.study(wall(**fault), TILE, like=good["how"] and good))


def test_the_two_parts_and_the_u_are_read_off_the_maps(good):
    assert good["how"]["by"] == "kind"
    joint = good["parts"]["low"]
    assert 0.40 < joint["share"] < 0.52                                    # 1 - 108/128 * 44/64 = 0.42 and the ragged edge
    b = good["border"]
    assert b["width"] == pytest.approx(40, abs=7)
    c = b["low"]["height"][0]
    assert -c.min() == pytest.approx(1.6, abs=0.25)
    assert np.all(np.diff(c[:9]) < 0) and c[0] > 0.35 * c.min(), "a U: it starts near the brick's level and keeps sinking"
    text = "\n".join(R.describe(good, {"high": "brick", "low": "mortar"}))
    assert "mortar is a round U" in text and "told apart by" in text


@pytest.mark.parametrize("fault, check", [("flat", "section"), ("hard", "soft"), ("blurred", "relief"), ("blurred", "shades"), ("loose", "follows"), ("even", "pieces"), ("stains", "far lightness"), ("bands", "bands")])
def test_a_fault_put_in_on_purpose_is_found(good, fault, check):
    rows = found(good, **{fault: True})
    names = [r["check"] for r in rows]
    assert check in names[:5], [r["says"] for r in rows]
    again = [r["check"] for r in found(good, seed=50)]
    assert check not in again, "it is found in the same wall laid anew as well"


def test_the_same_wall_has_no_faults(good):
    assert R.compare(good, good) == []
    rows = found(good, seed=50)
    assert sum(r["shows"] for r in rows) < 2.0, [(r["shows"], r["says"]) for r in rows]


def test_joints_that_show_in_the_relief_alone():
    s = S.study(wall(one_colour=True), TILE)
    assert s["how"]["by"] == "joints"
    assert 0.1 < s["parts"]["low"]["share"] < 0.5
    rough = {**wall(), "height": (0.5 + 0.12 * noise(20, 3, 4)).clip(0, 1).astype(np.float32), "albedo": np.full((N, N, 3), 0.2, np.float32), "rough": np.full((N, N), 0.8, np.float32)}
    s = S.study(rough, TILE)
    assert s["how"]["by"] is None and list(s["parts"]) == ["whole"] and s["border"] is None


def test_a_missing_part_is_the_first_finding(good):
    plain = {**wall(), "albedo": np.full((N, N, 3), 0.2, np.float32), "rough": np.full((N, N), 0.8, np.float32), "height": (0.5 + 0.1 * noise(20, 3, 4)).clip(0, 1).astype(np.float32)}
    rows = R.compare(good, S.study(plain, TILE, like=good))
    assert rows[0]["check"] == "parts" and "layer(" in rows[0]["fix"]


def test_every_piece_of_advice_names_nodes_that_exist(good):
    from patina.core.registry import get_registry

    rows = [r for f in ("flat", "hard", "blurred", "loose", "even", "stains", "bands") for r in found(good, **{f: True})] + R.compare(found_study(), good)
    known = set(get_registry().names())
    assert all(r["fix"] and r["says"] for r in rows)
    called = {w for r in rows for w in re.findall(r"\b([a-z_]+)\(", r["fix"])} - {"layer", "surface", "material", "mix"}
    assert called and called <= known, called - known


def found_study():
    return S.study(wall(blurred=True, flat=True, even=True), TILE)


def test_distances_and_pieces_against_the_plain_way():
    rng = np.random.default_rng(0)
    m = np.zeros((64, 64), bool)
    m[rng.integers(0, 64, 9), rng.integers(0, 64, 9)] = True
    d, at = S.nearest(m, 20)
    ys, xs = np.nonzero(m)
    y, x = np.mgrid[0:64, 0:64]
    dy, dx = (np.abs(a[..., None] - b) for a, b in ((y, ys), (x, xs)))
    want = np.sqrt(np.minimum(dy, 64 - dy) ** 2 + np.minimum(dx, 64 - dx) ** 2).min(-1)
    near = want <= 20
    np.testing.assert_allclose(d[near], want[near], atol=1e-4)
    assert (d[~near] == 21).all() and m.ravel()[at[near]].all()
    m = np.zeros((32, 32), bool)
    m[4:9, 4:9] = m[20:24, 0:3] = m[20:24, 30:32] = True                  # the second one runs over the border
    ids = S.label(m)
    assert len(np.unique(ids)) == 3 and ids[21, 1] == ids[21, 31] != ids[5, 5]


def files(tmp_path):
    """The wall as a scan folder, and a recipe of a plain wall."""
    from PIL import Image

    folder = tmp_path / "Brick_Test"
    folder.mkdir()
    m = wall()
    srgb = np.where(m["albedo"] <= 0.0031308, m["albedo"] * 12.92, 1.055 * np.maximum(m["albedo"], 1e-9) ** (1 / 2.4) - 0.055)
    Image.fromarray((srgb.clip(0, 1) * 255).round().astype(np.uint8)).save(folder / "albedo.png")
    Image.fromarray((m["rough"] * 255).round().astype(np.uint8)).save(folder / "roughness.png")
    Image.fromarray((m["height"] * 65535).round().astype(np.uint16)).save(folder / "displacement.png")
    for k, v in (("normal", (128, 128, 255)), ("ao", (255, 255, 255))):
        Image.new("RGB", (N, N), v).save(folder / f"{k}.png")
    (folder / "asset.json").write_text(json.dumps({"meta": [{"key": "scanArea", "value": "1x1 m"}, {"key": "height", "value": f"{m['depth']} m"}]}))
    (folder / "height.json").write_text(json.dumps({"depth_m": m["depth"]}))
    rec = tmp_path / "wall.pat"
    rec.write_text('b = tiles(count=(4, 8), row_offset=0.5, gap=0.02, bevel=0.008, height_var=0.15, wear=0.4)\nmaterial(relief=0.004, tile_size=1, base=surface(albedo=mix("#8a665c", "#77736d", b.edge), '
                   'roughness=0.85, height=b.height))\n')
    return rec, folder


def test_command_and_mcp(tmp_path, monkeypatch, capsys):
    pytest.importorskip("mcp")
    from patina.cli import main

    rec, folder = files(tmp_path)
    monkeypatch.setenv("PATINA_CACHE_DIR", str(tmp_path / "cache"))
    out = tmp_path / "s.png"
    assert main(["study", str(folder), "--size", "512", "--names", "brick,mortar", "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "mortar is a round U" in text and out.is_file()
    assert main(["study", str(rec), str(folder), "--size", "512", "-o", str(out), "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["findings"] and {"check", "view", "says", "fix", "shows"} <= set(rep["findings"][0])
    assert main(["study", str(rec), str(tmp_path / "none")]) == 1
    from patina import mcp_server as M

    monkeypatch.setenv(M.OUT_ENV, str(tmp_path / "out"))
    got = M.tool_study_surface(str(folder), names="brick,mortar")
    assert any("mortar" in ln for ln in json.loads(got[0].text)["describes"]) and got[1].type == "image"


def test_the_study_of_a_scan_is_kept(tmp_path, monkeypatch):
    m = wall()
    monkeypatch.setenv("PATINA_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(S, "scan_maps", lambda folder, size: (m, TILE))
    _, _, first = S.scan_study("x", N)
    assert len(list((tmp_path / "study").glob("*.npz"))) == 1
    monkeypatch.setattr(S, "study", None)                                  # the second time nothing is measured
    _, _, again = S.scan_study("x", N)
    assert R.plain(first) == R.plain(again) and R.compare(first, again) == [] and R.describe(first) == R.describe(again)
    assert all((a == b).all() for a, b in zip(first["masks"], again["masks"]))


def test_reference_tools_of_the_server_answer(tmp_path, monkeypatch):
    """analyze, probe and realism once called a helper that did not exist, and only the server used that code."""
    pytest.importorskip("mcp")
    from PIL import Image

    from patina import mcp_server as M

    monkeypatch.setenv(M.OUT_ENV, str(tmp_path / "out"))
    pic = tmp_path / "wall.png"
    Image.fromarray((wall()["albedo"].clip(0, 1) ** (1 / 2.2) * 255).round().astype(np.uint8)).save(pic)
    assert M.tool_analyze_reference(str(pic), include_scans=False)[-1].type == "image"
    assert M.tool_probe_reference(str(pic), at=[[0.5, 0.5]])[-1].type == "image"
    assert M.tool_check_realism('b = tiles(count=(4, 8), row_offset=0.5, gap=0.02, bevel=0.008, height_var=0.15, wear=0.4)\nmaterial(relief=0.004, base=surface(albedo="#8a665c", roughness=0.85, height=b.height))\n', str(pic))[-1].type == "image"


def test_scan_and_recipe_are_loaded_side_by_side_without_locking_up(tmp_path):
    """The scan and the recipe once waited for each other's imports for ever: while the recipe renders, the thread with the scan may not
    import anything of patina. A fresh process, because modules are imported once only."""
    code = """if 1:
        import sys, threading
        late = []
        def watch(event, args):
            if event == "import" and str(args[0]).startswith("patina") and threading.current_thread() is not threading.main_thread():
                late.append(args[0])
        sys.addaudithook(watch)
        from patina.cli import load
        from patina.preview import study_report as R
        rep, _ = R.run(sys.argv[1], sys.argv[2], size=128, load=lambda p: load(str(p), require_material=True)[0])
        assert rep["findings"] and not late, late
    """
    rec, folder = files(tmp_path)
    env = {**os.environ, "PATINA_CACHE_DIR": str(tmp_path / "cache")}
    r = subprocess.run([sys.executable, "-c", code, str(rec), str(folder)], capture_output=True, text=True, timeout=100, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
