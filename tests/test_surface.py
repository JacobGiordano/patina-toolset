"""What the realism check measures on one material (patina/preview/surface.py), against answers known from outside the code: slopes of a
tilted plane and of a wave, the contrast of white noise per size of detail, the number of copies in a tile. Then each fault, made on one
material that passes, has to be named for the right reason."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from patina.preview import realism as R
from patina.preview import surface as S

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
N = 512


def unit(n):
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def waves(across=6, down=9, depth=0.02):
    """Height 0..1 of two crossed waves and the normals of that surface, `depth` tile widths deep, worked out by hand (y down)."""
    y, x = (np.mgrid[0:N, 0:N] + 0.5) / N
    a, b = 2 * np.pi * across, 2 * np.pi * down
    h = 0.5 + 0.25 * np.sin(a * x) + 0.25 * np.sin(b * y)
    sx, sy = depth * 0.25 * a * np.cos(a * x), depth * 0.25 * b * np.cos(b * y)
    return h, unit(np.stack([-sx, -sy, np.ones_like(sx)], -1)), sx, sy


def spectrum_noise(power, seed=0):
    """Noise whose contrast falls with the size of detail like frequency ** -power."""
    r = np.maximum(S._radius(N), 1)
    f = np.fft.rfft2(np.random.default_rng(seed).standard_normal((N, N))) * r ** -power
    return np.fft.irfft2(f, s=(N, N))


def test_slope_of_a_tilted_plane():
    """30 degrees up to the right, and 45 degrees down the tile (y down: the normal then leans down)."""
    right = np.broadcast_to([-np.sin(np.pi / 6), 0, np.cos(np.pi / 6)], (8, 8, 3))
    sx, sy = S.slopes(right)
    assert np.allclose(sx, np.tan(np.pi / 6)) and np.allclose(sy, 0)
    falls = np.broadcast_to([0, np.sin(np.pi / 4), np.cos(np.pi / 4)], (8, 8, 3))
    assert np.allclose(S.slopes(falls)[1], -1)


def test_normals_against_the_height_they_belong_to():
    h, n, _, _ = waves(depth=0.02)
    got = S.agreement(h, n)
    assert got["across"] == pytest.approx(1, abs=0.01) and got["down"] == pytest.approx(1, abs=0.01)
    assert got["depth"] == pytest.approx(0.02, rel=0.02)
    flipped = S.agreement(h, n * [1, -1, 1])
    assert flipped["across"] > 0.99 and flipped["down"] < -0.99
    other = S.agreement(h, waves(across=7, down=11)[1])
    assert abs(other["across"]) < 0.05 and abs(other["down"]) < 0.05


def test_height_rebuilt_from_normals():
    h, n, _, _ = waves(depth=0.02)
    back = S.rebuilt_height(n) / N
    assert np.allclose(back - back.mean(), 0.02 * (h - h.mean()), atol=2e-4)


def test_crispness_of_noise_with_a_known_spectrum():
    """Static has the same power everywhere, and each octave has four times the area of the last: twice the contrast. Contrast falling like
    frequency ** -1 halves it again: equal; ** -1.5 leaves 1 / sqrt(2). One slow wave has no fine detail at all."""
    assert S.crispness([np.fft.rfft2(waves()[0])], N) == 0.0
    for power, want in ((0, 2.0), (1, 1.0), (1.5, 0.7071)):
        assert S.crispness([np.fft.rfft2(spectrum_noise(power))], N) == pytest.approx(want, rel=0.05)


def test_noise_has_no_shape_whatever_its_histogram():
    a = spectrum_noise(1)
    stones = np.random.default_rng(2).random((40, 2)) * N
    y, x = np.mgrid[0:N, 0:N]
    d = np.sort(np.stack([np.hypot((x - u + N / 2) % N - N / 2, (y - v + N / 2) % N - N / 2) for u, v in stones]), 0)
    for values in (a, np.exp(2 * a / a.std()), (a > 0) * 1.0 + 0.01 * a):
        assert abs(S.shape([np.fft.rfft2(S.bell(values))], N)) < 0.12
    assert S.shape([np.fft.rfft2(S.bell(np.minimum(d[1] - d[0], 6) + 0.2 * a / a.std()))], N) > 0.5


@pytest.mark.parametrize("copies", [2, 3, 5])
def test_copies_in_one_tile_are_counted(copies):
    """A picture made only of waves that fit `copies` times into the tile repeats that often, whole pixels or not."""
    f = np.fft.rfft2(np.random.default_rng(1).random((N, N)))
    f[np.round(np.fft.fftfreq(N) * N) % copies != 0] = 0
    f[:, np.arange(N // 2 + 1) % copies != 0] = 0
    assert S.repeats(np.fft.irfft2(f, s=(N, N))) == copies
    assert S.repeats(np.random.default_rng(1).random((N, N))) == 1


def test_link_finds_the_size_at_which_a_map_copies_the_height():
    h, other = spectrum_noise(1.0, 1), spectrum_noise(1.0, 2)
    assert S.link(3 - 2 * h, h)[0] == pytest.approx(-1, abs=1e-3)
    assert abs(S.link(other, h)[0]) < 0.5
    n = h.shape[0]
    r = np.maximum(S._radius(n), 1e-9)
    near = np.exp(-(np.log2(r * 32 / n) / 0.6) ** 2)                     # the height at marks 32 pixels apart, something else at all other sizes
    mixed = np.fft.irfft2(np.fft.rfft2(h) * near + np.fft.rfft2(other) * (1 - near), s=(n, n))
    v, size = S.link(mixed, h)
    assert size == 32 and v > 0.9
    assert S.link(np.zeros_like(h), h) == (0.0, S.LINK_SIZES[0])


def test_a_note_says_that_colour_is_the_height_map_again():
    limits = {"links": {"colour_copies_height": [0.7, 0.9], "gloss_copies_height": [0.7, 0.9]}}
    m = {"size": 1024, "colour_copies_height": -0.95, "colour_copies_height_at": 64, "gloss_copies_height": 0.8, "gloss_copies_height_at": 128}
    note, = S.copies(m, limits)
    assert "colour follows the height by 0.95 at marks 1/16 of the tile" in note and "no scan is above 0.90" in note
    assert "roughness follows the height by 0.80 at marks 1/8 of the tile" in note and "9 of 10 scans" in note
    assert S.copies({**m, "colour_copies_height": 0.6, "gloss_copies_height": None}, limits) == []
    assert S.copies(m, limits, {"colour_copies_height": 0.96, "gloss_copies_height": 0.81}) == []       # the original does it too


def test_rows_of_bricks_are_no_copies():
    """The joints repeat, the faces do not."""
    a = np.random.default_rng(3).random((N, N)) * 20
    a[::64] = 60
    a[:, ::64] = 60
    assert S.repeats(a) == 1


# --------------------------------------------------------------------------- limits


def test_real_scans_pass_limits_taken_from_the_others():
    measured = {n: r for n, r in json.loads(S.RANGE_FILE.read_text())["measured"].items() if r["kind"] not in S.NOT_SOLID}
    failed = []
    for n, r in measured.items():
        others = [x for m, x in measured.items() if m != n]
        lim = S.limits_from([x["real"] for x in others], S.fault_edges({k: [x[k] for x in others] for k in ("enlarged", "static", "noise")}))
        if S.check(r["real"], lim)[0]:
            failed.append(n)
    assert len(measured) >= 21 and len(failed) <= 2, failed


def test_too_few_scans_of_a_kind_are_said_so():
    _, words = S.limits_for("snow")
    assert "only 3 scans of snow" in words and "too few" in words and "all kinds" in words
    _, words = S.limits_for("water")
    assert "only one scan" in words


def test_a_kind_with_enough_scans_gets_its_own_range(monkeypatch):
    monkeypatch.setattr(S, "MIN_SCANS", 4)
    lim, words = S.limits_for("masonry")
    everything, _ = S.limits_for()
    assert words == "compared with 4 scans of masonry"
    assert lim["seen"]["steep"][1] < everything["seen"]["steep"][1]


# --------------------------------------------------------------------------- each fault by its name


@pytest.fixture(scope="module")
def good(gpu_spec):
    """A shipped recipe that passes, rendered once."""
    from patina.cli import load
    from patina.core.evaluator import evaluate

    mp = pytest.MonkeyPatch()
    mp.setenv("PATINA_DEVICE", gpu_spec)
    doc, _, _ = load(str(ROOT / "presets" / "old_brick_wall.pat"), require_material=True)
    res = evaluate(doc, size=(1024, 1024), outputs=["albedo", "roughness", "height", "normal"])
    mp.undo()
    f, lin = res.fields, np.clip(res.fields["albedo"][..., :3], 0, 1)
    return {"albedo": np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.maximum(lin, 1e-9) ** (1 / 2.4) - 0.055).astype(np.float32),
            "rough": f["roughness"].astype(np.float32), "height": f["height"].astype(np.float32), "normal": f["normal"][..., :3].astype(np.float32),
            "depth": res.material["depth"]}


def compare(maps, ref=None, **kw):
    return R.compare(ref["albedo"] if ref else None, maps["albedo"], like=ref is None, maps=maps, ref_maps=ref, height=maps["height"], depth=maps["depth"],
                     tile_size=2.0, **kw)


def soft(a, s=1.0):
    n = a.shape[0]
    f = np.exp(-2 * (np.pi * s) ** 2 * (np.fft.fftfreq(n)[:, None] ** 2 + np.fft.rfftfreq(n)[None] ** 2))
    one = lambda x: np.fft.irfft2(np.fft.rfft2(x) * f, s=(n, n)).astype(np.float32)  # noqa: E731
    return one(a) if a.ndim == 2 else np.stack([one(a[..., i]) for i in range(3)], -1)


def every(m, f):
    out = {k: f(v) if isinstance(v, np.ndarray) else v for k, v in m.items()}
    return {**out, "normal": unit(out["normal"])}


def weaker(n, k):
    return unit(np.concatenate([n[..., :2] / n[..., 2:] * k, np.ones_like(n[..., :1])], -1))


def test_a_good_recipe_passes(good):
    rep = compare(good, kind="masonry")
    assert rep["ok"], R.text(rep)
    assert "only 4 scans of masonry" in R.text(rep)
    assert compare(good, good)["ok"]


def _noise(m):
    from measure_surface_ranges import scrambled
    return {**scrambled(m), "depth": m["depth"]}


def _enlarged(m):
    from measure_surface_ranges import enlarged
    return enlarged(m)


FAULTS = {
    "blurred": (lambda m: every(m, soft), "blur", "blurred"),
    "enlarged": (_enlarged, "blur", "enlarged"),
    "no relief": (lambda m: {**m, "normal": np.broadcast_to(np.float32([0, 0, 1]), m["normal"].shape), "height": m["height"] * 0}, "relief", "hardly any relief"),
    "one roughness": (lambda m: {**m, "rough": np.full_like(m["rough"], 0.8)}, "gloss", "same everywhere"),
    "plastic": (lambda m: {**m, "rough": np.full_like(m["rough"], 0.8), "normal": unit(soft(m["normal"], 8)), "height": soft(m["height"], 8)}, "plastic", "looks like plastic"),
    "normals upside down": (lambda m: {**m, "normal": m["normal"] * np.float32([1, -1, 1])}, "normals", "upside down"),
    "normals of something else": (lambda m: {**m, "normal": _noise(m)["normal"]}, "normals", "does not belong to the height"),
    "no height": (lambda m: {**m, "height": np.full_like(m["height"], 0.5)}, "height", "height map is flat"),
    "too shallow": (lambda m: {**m, "depth": m["depth"] / 10}, "height", "shallower than the normal map"),
    "half the size": (lambda m: every(m, lambda a: np.tile(a[::2, ::2], (2, 2) + (1,) * (a.ndim - 2))), "repeats", "shows 2 times"),
    "noise": (_noise, "noise", "plain noise"),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_each_fault_is_named(good, fault):
    change, check, words = FAULTS[fault]
    for ref in (None, good):                             # against the natural range, and beside the original
        rep = compare(change(good), ref)
        assert not rep["ok"] and check in {f["check"] for f in rep["findings"]} and words in R.text(rep), R.text(rep)


def test_weaker_relief_and_wrong_size_show_beside_the_original(good):
    faint = {**good, "normal": weaker(good["normal"], 0.5), "depth": good["depth"] / 2}
    rep = compare(faint, good)
    assert [f["check"] for f in rep["findings"]] == ["relief"] and "weaker than in the reference" in R.text(rep)
    rep = compare(good, {**good, "tile_size": [1.0, 1.0]})
    assert [f["check"] for f in rep["findings"]] == ["size"] and "2 x 2 m" in R.text(rep)


def test_a_scan_folder_is_read_whichever_way_its_normals_point(tmp_path, good):
    from PIL import Image

    save = lambda name, a: Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)).save(tmp_path / name)  # noqa: E731
    save("Wall_Color.png", good["albedo"])
    save("Wall_Roughness.png", good["rough"])
    save("Wall_Height.png", good["height"])
    (tmp_path / "asset.json").write_text(json.dumps({"meta": [{"key": "scanArea", "value": "2x4 m"}]}))
    for way in (1, -1):
        save("Wall_Normal.png", good["normal"] * [1, way, 1] * 0.5 + 0.5)
        maps = R.folder_maps(tmp_path)
        assert np.abs(maps["normal"] - good["normal"]).mean() < 0.01
    assert maps["tile_size"] == [2.0, 4.0]


def test_the_four_map_comparison_reads_normals_against_height(good):
    """scripts/compare_reference.py with a scan folder: the same relief gives no flag about it, each of these gives its own."""
    import analyze_reference as AR

    png = lambda m: {**{k: m[k] for k in ("albedo", "rough", "height", "depth")}, "normal": m["normal"] * 0.5 + 0.5}  # noqa: E731
    ref = AR.measure(png(good))
    cases = {"": good, "upside down": FAULTS["normals upside down"][0](good), "does not belong to the height": FAULTS["normals of something else"][0](good),
             "height map is flat": FAULTS["no height"][0](good), "times as deep": FAULTS["too shallow"][0](good),
             "relief nx": {**good, "normal": weaker(good["normal"], 0.7), "depth": good["depth"] * 0.7}}
    for words, m in cases.items():
        flags = AR.report(ref, AR.measure(png(m)))[1]
        assert any(words in f for f in flags) if words else not flags, (words, flags)
