"""Tests for single-image reference deconstruction (`patina analyze`) and single-image compare mode."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from patina.cli import main
from patina.preview import analyze as AN


def _make_grid_image(path: Path, nx: int = 8, ny: int = 12, size: int = 512) -> Path:
    """Synthetic tiling brick/tile grid with 2 distinct colours for deterministic period & palette tests."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :] = (160, 82, 54)   # brick red
    # Mortar lines centered in each cell so the border wraps seamlessly (brick on both 0 and size-1)
    for i in range(nx):
        x = int(round((i + 0.5) * size / nx))
        img[:, max(0, x - 2):min(size, x + 2)] = (205, 198, 188)
    for j in range(ny):
        y = int(round((j + 0.5) * size / ny))
        img[max(0, y - 2):min(size, y + 2), :] = (205, 198, 188)
    Image.fromarray(img, "RGB").save(path)
    return path


def test_analyze_detects_grid_palette_and_writes_sheet(tmp_path, capsys):
    ref = _make_grid_image(tmp_path / "bricks.png", nx=8, ny=12)
    out = tmp_path / "bricks.deconstruct.png"
    assert main(["analyze", str(ref), "-o", str(out), "--no-scans", "--px", "256", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["ok"] is True and out.is_file()
    assert rep["grid"]["count_x"] == 8 and rep["grid"]["count_y"] == 12
    assert rep["seam"]["tileable"] is True
    assert len(rep["palette"]) >= 2 and rep["palette"][0]["share_pct"] > 70.0
    assert len(rep["crops"]) == 3
    im = Image.open(out)
    assert im.width > 1000 and im.height > 500


def _wall(nx, ny, joint, shift, light=False, tone=0.05, size=512, seed=0):
    """Bricks drawn one by one: nx across, ny courses, each course moved by `shift` of a brick, joints `joint` pixels wide."""
    rng = np.random.default_rng(seed)
    a = 0.55 + rng.normal(0, 0.03, (size, size))
    for r in range(ny):
        y0, y1 = round(r * size / ny), round((r + 1) * size / ny)
        for c in range(nx):
            x0, x1 = round((c + r * shift) * size / nx), round((c + 1 + r * shift) * size / nx)
            a[y0:y1, np.arange(x0, x1) % size] += rng.normal(0, tone)
            a[y0:y1, np.arange(x0, x0 + joint) % size] = 0.85 if light else 0.2
        a[y0:y0 + joint] = 0.85 if light else 0.2
    return np.clip(a, 0, 1).astype(np.float32)


@pytest.mark.parametrize("nx,ny,joint,shift,light", [
    (4, 8, 4, 0.5, False), (4, 8, 10, 0.5, True), (3, 9, 4, 0.0, False), (8, 24, 3, 1 / 3, False), (8, 28, 3, 0.5, True),
    (6, 6, 4, 0.0, False), (7, 20, 3, 0.5, False), (2, 2, 4, 0.0, False), (12, 5, 4, 0.25, True)])
def test_bricks_are_counted_as_drawn(nx, ny, joint, shift, light):
    """Joints have two edges, and a running bond has joints at half bricks: neither may double or triple the count."""
    g = AN.detect_grid_period(_wall(nx, ny, joint, shift, light))
    assert (g["count_x"], g["count_y"]) == (nx, ny)
    if ny % 2 == 0 or shift != 0.5:
        assert g["row_offset"] == pytest.approx(shift, abs=0.03) and g["running_bond"] == (shift == 0.5)


def test_no_count_where_there_is_no_grid():
    """Noise with broad patches: two or three blotches in a row are not two or three bricks."""
    n = 512
    r = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None]) * n
    for seed in range(4):
        a = np.fft.irfft2(np.fft.rfft2(np.random.default_rng(seed).standard_normal((n, n))) / np.maximum(r, 1), s=(n, n))
        g = AN.detect_grid_period((0.5 + 0.15 * a / a.std()).astype(np.float32))
        assert g["count_x"] is None and g["count_y"] is None and not g["running_bond"]


def test_report_says_when_nothing_was_counted(tmp_path, capsys):
    ref = tmp_path / "noise.png"
    Image.fromarray((np.random.default_rng(0).random((256, 256)) * 255).astype(np.uint8)).convert("RGB").save(ref)
    assert main(["analyze", str(ref), "--no-scans", "--px", "192"]) == 0
    out = capsys.readouterr().out
    assert "no clear count across" in out and "count them by eye" in out


def test_compare_reference_single_image_mode(tmp_path):
    ref = _make_grid_image(tmp_path / "target.png", nx=6, ny=6, size=256)
    pat = tmp_path / "r.pat"
    pat.write_text(
        't = tiles(count=(6, 6), gap=0.015, bevel=0.004)\n'
        'base = surface(albedo=mix("#cdc6bc", "#a05236", t.height), roughness=0.8, height=t.height)\n'
        'material(base=base, relief=0.015)\n',
        encoding="utf-8",
    )
    out = tmp_path / "cmp.png"
    root = Path(__file__).resolve().parent.parent
    res = subprocess.run(
        [sys.executable, str(root / "scripts" / "compare_reference.py"),
         str(pat), str(ref), "-o", str(out), "--size", "256", "--tile", "256", "--json"],
        capture_output=True, text=True, check=True, cwd=root,
    )
    rep = json.loads(res.stdout)
    assert rep["mode"] == "single_image" and out.is_file()
    assert rep["w1_lum"] < 0.08


def test_probe_auto_targeted_line_and_edge_cases(tmp_path, capsys):
    ref = _make_grid_image(tmp_path / "bricks.png", nx=8, ny=12, size=256)
    out_auto = tmp_path / "auto.probe.png"
    assert main(["probe", str(ref), "-o", str(out_auto), "--px", "192", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["ok"] is True and out_auto.is_file() and len(rep["probes"]) == 4

    out_line = tmp_path / "line.probe.png"
    assert main(["probe", str(ref), "--line", "0.2,0.1,0.2,0.4", "-o", str(out_line), "--px", "192", "--json"]) == 0
    lrep = json.loads(capsys.readouterr().out)
    assert lrep["ok"] is True and out_line.is_file() and len(lrep["probes"]) == 1

    # Non-square (256x1024) and 1x1 tiny edge cases must never crash or produce NaN
    nonsq = tmp_path / "tall.png"
    Image.fromarray(np.full((1024, 256, 3), (120, 90, 70), dtype=np.uint8), "RGB").save(nonsq)
    rep_ns, _ = AN.analyze_image(nonsq, scan_root=None)
    assert rep_ns["size"] == [256, 1024]

    tiny = tmp_path / "one.png"
    Image.fromarray(np.full((1, 1, 3), (255, 255, 255), dtype=np.uint8), "RGB").save(tiny)
    rep_tiny, _ = AN.analyze_image(tiny, scan_root=None)
    assert rep_tiny["seam"]["tileable"] is True and rep_tiny["seam"]["x_ratio"] == 1.0
