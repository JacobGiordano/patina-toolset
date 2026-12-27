"""patina/preview/compare.py: the light that scan and recipe are judged in."""

import numpy as np
import pytest

from patina.preview import compare as K


def waves(n=256, depth=0.05):
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n
    h = 0.5 + 0.25 * np.sin(2 * np.pi * 4 * x) + 0.25 * np.cos(2 * np.pi * 3 * y)
    gx, gy = (np.roll(h, -1, a) - np.roll(h, 1, a) for a in (1, 0))
    v = np.stack([-gx * 0.5 * n * depth, -gy * 0.5 * n * depth, np.ones_like(h)], -1)
    return h.astype(np.float32), (v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(np.float32)


@pytest.mark.parametrize("depth", [0.01, 0.05])
def test_depth_comes_from_the_normals(depth):
    h, n = waves(depth=depth)
    rng = np.random.default_rng(1)
    assert K.fit_depth(h, n) == pytest.approx(depth, rel=0.01)
    assert K.fit_depth(h + rng.normal(0, 0.002, h.shape), n + rng.normal(0, 0.02, n.shape)) == pytest.approx(depth, rel=0.15)
    assert K.fit_depth(h, n * [1, 1, 1] * np.array([-1, -1, 1])) == 0.0        # a relief the normals contradict gives no shadows


def flat(n=96, albedo=1.0, height=None):
    up = np.zeros((n, n, 3), np.float32)
    up[..., 2] = 1
    return {"albedo": np.full((n, n, 3), albedo, np.float32), "normal": up, "roughness": np.full((n, n), 0.9, np.float32),
            "metallic": np.zeros((n, n), np.float32), "height": np.zeros((n, n), np.float32) if height is None else height}


def test_white_level_ground_is_one(gpu_device):
    """Sun and sky together light it with exactly 1, and the surface returns all of it (OpenPBR conserves energy)."""
    x = K.trace(flat(), depth=0.05, spp=64, device=gpu_device).mean((0, 1))
    assert x.mean() == pytest.approx(1.0, abs=0.02)
    assert np.ptp(x) < 0.08                                                   # sun warm, sky cool, together close to neutral


def test_light_comes_from_the_upper_left_and_a_shadow_has_the_right_length(gpu_device):
    n = 128
    h = np.zeros((n, n), np.float32)
    h[40:72, 40:72] = 1
    x = K.trace(flat(n, 0.3, h), depth=0.1, spp=32, device=gpu_device).mean(-1)
    d = np.array([x[72 + k, 72 + k - 8 : 72 + k + 1].mean() for k in range(40)])        # along the diagonal behind the block
    lit = x[8:24, 8:24].mean()
    length = 0.1 * n * abs(K.SUN[0]) / K.SUN[2]                               # height x cot of the sun, per axis
    assert d[1:int(length) - 3].max() < 0.6 * lit and d[int(length) + 12:].min() > 0.85 * lit


def test_a_deep_gap_is_dark_without_an_ao_map(gpu_device):
    n = 128
    h = np.ones((n, n), np.float32)
    h[:, 60:66] = 0
    h[60:66, :] = 0
    x = K.trace(flat(n, 0.3, h), depth=0.1, spp=48, device=gpu_device).mean(-1)
    assert x[62:64, 62:64].mean() < 0.35 * x[10:40, 10:40].mean()             # 6 texels wide, 13 deep


def test_ao_map_and_height_unit_do_not_matter(gpu_device):
    h, nrm = waves(96)
    m = {**flat(96, 0.4, h), "normal": nrm}
    a = K.lit({**m, "depth": 0.05, "ao": np.zeros((96, 96), np.float32)}, spp=16, device=gpu_device)[0]
    b = K.lit({**m, "height": h * 10 + 3, "depth": 0.005}, spp=16, device=gpu_device)[0]
    c = K.lit({**m, "depth": None}, spp=16, device=gpu_device)[0]             # fitted to the normals
    assert np.abs(a - b).max() < 0.02 and np.abs(a - c).mean() < 0.02


@pytest.mark.parametrize("wide", [2, 60])
def test_a_shadow_is_black_to_its_end(gpu_device, monkeypatch, wide):
    """Sun alone, no bounced light: behind a wall of 80 texels, thick or thin, nothing is lit until the shadow ends at 80 x cot."""
    n = 256
    monkeypatch.setattr(K, "SUN_SHARE", 1.0)
    h = np.zeros((n, n), np.float32)
    h[:, 80 - wide:80] = 1
    row = K.trace(flat(n, 0.5, h), depth=80 / n, crop=(82, 100, 130), spp=32, bounces=0, sun=(-1.0, 0.0, 1.0), device=gpu_device)[..., 1].mean(0)
    lit = row[-20:].mean()
    assert row[:70].max() < 0.01 * lit
    assert 76 <= 2 + (row < 0.5 * lit).sum() <= 82


def test_a_trench_sees_the_same_sky_at_every_size(gpu_device, monkeypatch):
    """The sky alone on the floor of a trench half as deep as wide: 0.67 of open ground, worked out by hand from the cosine rule and the
    tracer's sky (1.34 at the horizon to 0.72 overhead). It is a matter of angles, so 20 texels or 160 must not matter."""
    n = 256
    monkeypatch.setattr(K, "SUN_SHARE", 0.0)

    def middle(h, depth):
        return K.trace(flat(n, 0.5, h), depth=depth, crop=(120, 0, 16), spp=256, bounces=0, device=gpu_device)[..., 1].mean()

    for w in (10, 80):
        h = np.ones((n, n), np.float32)
        h[:, 128 - w:128 + w] = 0
        assert middle(h, w / n) / middle(None, 0.0) == pytest.approx(0.67, abs=0.03), w


def test_from_a_low_angle_things_stand_where_they_should(gpu_device):
    """A bright wall across a dark tile: from 30 degrees its side shows below its top."""
    n, high = 128, 0.125
    h, a = np.zeros((n, n), np.float32), np.full((n, n, 3), 0.02, np.float32)
    h[48:80], a[48:80] = 1, 0.9
    m = {**flat(n, height=h), "albedo": a}
    x = K.trace(m, depth=high, spp=16, above=30, device=gpu_device).mean((1, 2))
    assert len(x) == 64
    # the middle of the height lies in the middle of the picture: a row is y * sin 30 - (z - half the height) * cos 30
    row = lambda y, z: y * 0.5 - (z - high / 2) * n * np.cos(np.pi / 6)  # noqa: E731
    on = np.flatnonzero(x > 0.15)
    assert on[0] == pytest.approx(row(48, high), abs=1.5) and on[-1] + 1 == pytest.approx(row(80, high / 2), abs=1.5)      # the lower half of the side has the ground's texel
    assert K.trace(flat(32), depth=0.05, spp=64, above=90, device=gpu_device).mean() == pytest.approx(1, abs=0.02)
    # rough ground is brighter with the sun behind the viewer, darker against it, and as bright as from above on average
    x = [K.trace(flat(32), depth=0.05, spp=64, above=30, sun=(0.735 * np.sin(t), 0.735 * np.cos(t), 0.68), device=gpu_device).mean() for t in np.arange(8) * np.pi / 4]
    assert x[0] > 1.2 > 0.8 > x[4] and np.mean(x) == pytest.approx(1, abs=0.04)


def test_the_relief_sheet(tmp_path, capsys):
    import json

    from PIL import Image

    from patina import cli

    f = tmp_path / "a.pat"
    f.write_text('b = tiles(count=(4, 4), gap=0.05).height\nmaterial(albedo="#808080", roughness=0.7, metallic=0, height=b, relief=0.1, tile_size=1)\n')
    assert cli.main(["sheet", str(f), "--mode", "relief", "--size", "128"]) == 0
    said = capsys.readouterr().out
    assert "100 mm deep" in said and "stretched" in said and Image.open(tmp_path / "a.relief.png").width > 1900
    assert cli.main(["sheet", str(f), "--mode", "relief", "--size", "128", "--crop", "8,8,32", "--json", "-o", str(tmp_path / "b.png")]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["crop"] == [8, 8, 32] and r["steep_pct"] > 2 and (tmp_path / "b.png").is_file()
    for wrong in (["--crop", "8,8"], ["--crop", "0,0,999"], ["--against", str(f)]):
        assert cli.main(["sheet", str(f), "--mode", "relief", "--size", "128", *wrong]) != 0
