"""How deep a scan is (patina/tex/height_fit.py, scan.py, scripts/import_megascans.py): round stones of known size, whose slopes are
geometry and not a filter of ours."""

import importlib.util
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from patina.tex import height_fit
from patina.tex import scan as S

N, SIDE = 512, 2.0                                    # texels, metres
CELL, BALL, RISE = SIDE / 8, 0.15, 0.06              # stones: caps of a 15 cm ball that stand 6 cm out of flat ground


def stones():
    """(height in metres, true slopes) at the texel centres, y down the image."""
    y, x = ((np.mgrid[0:N, 0:N] + 0.5) * SIDE / N) % CELL - CELL / 2
    level = BALL - RISE
    z = np.sqrt(np.maximum(BALL ** 2 - x * x - y * y, 0))
    on = z > level
    return np.where(on, z - level, 0.0), np.where(on, -x / np.maximum(z, level), 0.0), np.where(on, -y / np.maximum(z, level), 0.0)


def normals(sx, sy):
    n = np.stack([-sx, -sy, np.ones_like(sx)], -1)
    return (n / np.linalg.norm(n, axis=-1, keepdims=True)).astype(np.float32)


@pytest.mark.parametrize("levels, lo, hi", [(None, 0.0, 1.0), (256, 0.0, 1.0), (24, 0.45, 0.55), (None, -3.0, 40.0)])
def test_depth_of_round_stones(levels, lo, hi):
    """Any grey range, down to 24 levels in all, and a normal map with fine grain the height map does not have."""
    h, sx, sy = stones()
    g = h / RISE
    if levels:
        g = np.round(g * (levels - 1)) / (levels - 1)
    rng = np.random.default_rng(3)
    for grain in (0.0, 0.3):
        n = normals(sx + rng.normal(0, grain, sx.shape), sy + rng.normal(0, grain, sx.shape))
        k, agreement = height_fit.scale((lo + (hi - lo) * g).astype(np.float32), n, (SIDE, SIDE))
        assert k * (hi - lo) == pytest.approx(RISE, rel=0.06), (levels, grain)
        assert agreement > 0.8


def test_another_relief_gives_no_depth():
    h, sx, sy = stones()
    assert height_fit.scale(h, normals(-sx, -sy)) == (0.0, 0.0)                       # stones against holes
    assert height_fit.scale(h, normals(sx * 0, sy * 0)) == (0.0, 0.0)                 # a flat normal map
    assert height_fit.scale(h, normals(np.roll(sy, 37, 0), np.roll(sx, 11, 1)))[1] < 0.5


def write_set(folder, *, stated, green_up=True, levels=256):
    h, sx, sy = stones()
    n = normals(sx, sy) * [1, -1 if green_up else 1, 1]
    folder.mkdir(parents=True)
    grey = np.round(100 + 90 * np.round(h / RISE * (levels - 1)) / (levels - 1)).astype(np.uint8)
    for f in ("displacement", "roughness", "ao"):
        Image.fromarray(grey, "L").save(folder / f"{f}.png")
    Image.fromarray(np.stack([grey] * 3, -1), "RGB").save(folder / "albedo.png")
    Image.fromarray((n * 127.5 + 128).astype(np.uint8), "RGB").save(folder / "normal.png")
    (folder / "asset.json").write_text(json.dumps({"meta": [
        {"key": "scanArea", "value": f"{SIDE:g}x{SIDE:g} m"}, {"key": "height", "value": f"{stated:g} m"}]}))


@pytest.mark.parametrize("green_up", [True, False])
def test_a_set_with_a_wrong_stated_height(tmp_path, green_up):
    write_set(tmp_path / "Stones", stated=0.011, green_up=green_up)
    info = S.resolve("Stones", tmp_path)
    assert info.height_m == pytest.approx(RISE, rel=0.05) and info.height_from == "normal map"
    h = S.sample(info, N, repeat=(1, 1), unit="cm", normal_y="gl" if green_up else "dx", outputs=["height"])[0]["height"][0]
    assert h.min() == 0 and h.max() == pytest.approx(6.0, rel=0.05)
    assert np.abs(h - 100 * stones()[0]).max() < 0.35                               # centimetres, everywhere


def test_the_stated_height_counts_when_the_normal_map_is_flat(tmp_path):
    write_set(tmp_path / "Stones", stated=0.05)
    Image.fromarray(np.full((N, N, 3), (128, 128, 255), np.uint8), "RGB").save(tmp_path / "Stones" / "normal.png")
    info = S.resolve("Stones", tmp_path)
    assert info.height_m == 0.05 and info.height_from == "asset.json"
    h = S.sample(info, N, repeat=(1, 1), unit="cm", outputs=["height"])[0]["height"][0]
    assert h.min() == 0 and h.max() == pytest.approx(5)                             # over the range in use, not over 0..255


def test_height_json_is_checked(tmp_path):
    write_set(tmp_path / "Stones", stated=0.05)
    f = tmp_path / "Stones" / S.HEIGHT_FILE
    f.write_text('{"depth_m": 0.03}')
    info = S.resolve("Stones", tmp_path)
    assert info.height_m == 0.03 and info.height_from == S.HEIGHT_FILE
    for bad in ("{", '{"depth": 1}', '{"depth_m": -1}', '{"depth_m": "deep"}', "[]"):
        f.write_text(bad)
        with pytest.raises(S.ScanError) as e:
            S.resolve("Stones", tmp_path)
        assert e.value.code == "E220" and S.HEIGHT_FILE in e.value.message


def importer():
    spec = importlib.util.spec_from_file_location("import_megascans", Path(__file__).parent.parent / "scripts" / "import_megascans.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("exr", [True, False])
def test_the_importer_stores_height_and_depth(tmp_path, monkeypatch, exr):
    """From the float map when it can be read, else from the 8-bit one, which it says."""
    mod = importer()
    folder = tmp_path / "Stones"
    write_set(folder, stated=0.011, levels=24)
    fine = (0.45 + 0.1 * stones()[0] / RISE).astype(np.float32)

    def read(data):
        assert data == b"float map"
        if not exr:
            raise OSError("no reader")
        return fine
    monkeypatch.setattr(mod, "read_exr", read)
    jpg = io.BytesIO()
    Image.open(folder / "displacement.png").save(jpg, "JPEG", quality=95)
    with zipfile.ZipFile(tmp_path / "s.zip", "w") as z:
        z.writestr("a_2K_Displacement.exr", b"float map")
        z.writestr("a_2K_Displacement.jpg", jpg.getvalue())
    with zipfile.ZipFile(tmp_path / "s.zip") as z:
        said = mod.write_height(folder, z)
    assert ("8 bit" in said and "no reader" in said) == (not exr)
    info = S.resolve("Stones", tmp_path)
    assert info.height_from == S.HEIGHT_FILE and info.height_m == pytest.approx(RISE, rel=0.05)
    assert info.files["displacement"].name == S.HEIGHT_MAP
    h = S.sample(info, N, repeat=(1, 1), unit="mm", outputs=["height"])[0]["height"][0]
    assert h.min() == 0 and h.max() == pytest.approx(1000 * info.height_m)
    if exr:
        assert np.abs(h / h.max() - stones()[0] / stones()[0].max()).max() < 2e-5                 # nothing left of the 24 levels
