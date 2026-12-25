"""The realism check (patina/preview/realism.py): a clean drawing of a worn wall has to fail for the right
reason, the same wall in a second, slightly different picture has to pass."""

import json

import numpy as np
import pytest
from PIL import Image

from patina.preview import realism as R

N = 512


def noise(freq, seed, octaves=1):
    out, rng = np.zeros((N, N)), np.random.default_rng(seed)
    r = R._radius((N, N))
    for o in range(octaves):
        f = np.fft.rfft2(rng.standard_normal((N, N))) * np.exp(-(((r - freq * 2 ** o) / (0.4 * freq * 2 ** o)) ** 2))
        x = np.fft.irfft2(f, s=(N, N))
        out += x / x.std() * 0.6 ** o
    return out / out.std()


def wall(seed=1, wobble=3.0, dirt=0.09, grain=0.05, tint=(0.0, 0.0, 0.0), hue=0.03):
    """Brick courses; joints that wander, faces with grain, dirt across everything."""
    y, x = np.mgrid[0:N, 0:N].astype(float)
    y, x = y + wobble * noise(9, seed), x + wobble * noise(9, seed + 1)
    row = np.floor(y / 32)
    fx, fy = (x / 64 + 0.5 * (row % 2)) % 1, (y / 32) % 1
    joint = np.minimum(np.minimum(fx, 1 - fx) * 64, np.minimum(fy, 1 - fy) * 32) < 2.5
    light = 0.45 + dirt * noise(2.5, seed + 2) + grain * noise(20, seed + 3, 3)
    rgb = np.stack([light * 1.25, light * 0.85, light * 0.7], -1)
    rgb[..., 0] += hue * noise(6, seed + 4)
    rgb[..., 2] -= hue * noise(6, seed + 5)
    rgb[joint] = 0.68 + 0.5 * (light[joint][:, None] - 0.45)
    return np.clip(rgb + np.array(tint), 0, 1)


def checks(a, b, **kw):
    return {f["check"] for f in R.compare(a, b, **kw)["findings"]}


def test_a_second_picture_of_the_same_wall_passes():
    a = wall()
    soft = np.stack([R.lowpass(a[..., i], 90) for i in range(3)], -1)
    b = np.clip(soft * 1.03 + np.random.default_rng(0).normal(0, 0.02, a.shape), 0, 1)
    rep = R.compare(a, b)
    assert rep["ok"], R.text(rep)
    assert R.text(rep) == "REALISM: pass"


@pytest.mark.parametrize("change,reason", [
    ({"dirt": 0.0}, "patches"),
    ({"wobble": 0.0}, "lines"),
    ({"grain": 0.0}, "faces"),
    ({"hue": 0.0, "dirt": 0.05}, "patches"),
    ({"tint": (-0.05, 0.03, -0.02)}, "hue"),
])
def test_each_kind_of_fake_is_named(change, reason):
    a, b = wall(), wall(**change)
    rep = R.compare(a, b)
    assert reason in {f["check"] for f in rep["findings"]}, R.text(rep)
    assert "REALISM: FAIL" in R.text(rep)


def test_a_cast_in_one_corner_is_found_and_placed():
    """The average hides it: only the lower right quarter is too green."""
    a = wall()
    b = a.copy()
    b[N // 2:, N // 2:] += np.array([-0.06, 0.03, -0.03])
    f = [x for x in R.compare(a, np.clip(b, 0, 1))["findings"] if x["check"] == "hue"]
    assert f and "greener" in f[0]["message"] and ("bottom" in f[0]["message"] or "lower middle" in f[0]["message"])


def test_openings_must_be_sunk():
    a = wall(dirt=0.06)              # a very dark stain with a firm edge can still read as a hole
    a[120:260, 100:170] = 0.05
    a[120:260, 330:400] = 0.05
    found = R.openings(a)
    assert len(found) == 2
    assert np.allclose(found[0]["box"][1::2], [120 / N, 260 / N], atol=0.02)
    h = np.full((N, N), 0.9)
    assert "depth" in checks(a, a, height=h, depth=0.02)                       # painted on
    h[120:260, 100:170] = 0.0
    msg = [f for f in R.compare(a, a, height=h, depth=0.05, tile_size=4.0)["findings"] if f["check"] == "depth"]
    assert msg and "1 of 2" in msg[0]["message"] and "cm" in msg[0]["message"]    # one of them still is
    h[120:260, 330:400] = 0.0
    assert checks(a, a, height=h, depth=0.05) == set()
    h2 = 1.0 - h                                                             # standing out is not sunk
    assert "depth" in checks(a, a, height=h2, depth=0.05)


def test_a_hole_in_the_wrong_place_is_not_called_painted():
    a = wall(dirt=0.06)
    a[120:260, 100:170] = 0.05
    h = np.full((N, N), 0.9)
    h[120:260, 180:250] = 0.0                                                # built 80 pixels too far to the right
    msg = [f["message"] for f in R.compare(a, a, height=h, depth=0.05)["findings"] if f["check"] == "depth"]
    assert msg and "not where the reference has them" in msg[0] and "painted" not in msg[0]
    assert abs(float(msg[0].split("hole lies ")[1].split(" across")[0]) - 80 / N) < 0.05


def test_like_ignores_layout_and_colour_but_not_character():
    a = wall()
    other = np.roll(wall(seed=40), (70, 130), (0, 1))[..., [2, 1, 0]]                 # another wall, blue
    assert not checks(a, other, like=True) & {"place", "hue", "depth"}
    y = np.mgrid[0:2 * N, 0:2 * N][0]
    stripes = np.repeat((0.5 + 0.2 * np.sin(y / N * np.pi * 12))[..., None], 3, 2)     # everything at one size, nothing finer
    assert {"blur", "one_size"} <= checks(a, stripes, like=True)


def test_low_resolution_reference_is_judged_at_its_own_detail():
    """A 64 px original says nothing about fine grain, so grain in the remake is no fault."""
    a = wall(grain=0.03)
    small = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((64, 64), Image.Resampling.BOX)) / 255.0
    big = np.clip(a + 0.03 * noise(120, 9)[..., None], 0, 1)
    rep = R.compare(small, big)
    assert rep["cycles"] < 25 and not {f["check"] for f in rep["findings"]} & {"place", "hue", "faces"}, R.text(rep)


def test_cli(tmp_path, capsys, monkeypatch, gpu_spec):
    from patina.cli import main

    monkeypatch.setenv("PATINA_DEVICE", gpu_spec)
    ref = tmp_path / "wall.png"
    Image.fromarray((wall() * 255).astype(np.uint8)).save(ref)
    rec = tmp_path / "clean.pat"
    rec.write_text('b = tiles(count=(8, 16), row_offset=0.5, gap=0.008, bevel=0.002, height_var=0.15, wear=0.4)\n'
                   'material(base=surface(albedo=mix("#a3705c", "#b0b0b0", b.edge), roughness=0.8, height=b.height))\n')
    out = tmp_path / "r.png"
    assert main(["realism", str(rec), str(ref), "--size", "512", "-o", str(out), "--json"]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert not rep["ok"] and {"patches", "lines"} <= {f["check"] for f in rep["findings"]} and out.is_file()
    assert main(["realism", str(rec), str(tmp_path / "missing.png")]) == 1


@pytest.mark.parametrize("metres,words", [(2.0, None), (0.5, "3.1 cm high"), (8.0, "50.0 cm high")])
def test_courses_of_a_height_no_wall_has(metres, words):
    """wall() has 16 courses: 12.5 cm each in 2 m is a wall, in half a metre or 8 m it is not."""
    rep = R.compare(None, wall(wobble=1.0), like=True, kind="masonry", tile_size=metres)
    said = [f["message"] for f in rep["findings"] if f["check"] == "size"]
    assert words in said[0] if words else not said
