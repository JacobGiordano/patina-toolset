"""Derived maps against answers known from outside, not against a copy of their own formula: the reference checks only prove that
shader and mirror agree."""

import numpy as np
import pytest

from patina.tex.reference.normal_from_height import slope


def wave(period, n=240, axis=1):
    t = np.arange(n, dtype=np.float64) * 2 * np.pi / period
    h, s = np.sin(t), np.cos(t) * 2 * np.pi / period
    return (np.tile(h, (n, 1)), np.tile(s, (n, 1))) if axis else (np.tile(h[:, None], (1, n)), np.tile(s[:, None], (1, n)))


@pytest.mark.parametrize("axis", [1, 0])
@pytest.mark.parametrize("period, least", [(4, 0.63), (6, 0.82), (8, 0.90), (16, 0.97), (40, 0.99)])
def test_slope_of_a_wave_is_its_derivative(period, least, axis):
    h, true = wave(period, axis=axis)
    g = slope(h)[0 if axis else 1].astype(np.float64)
    kept = (g * true).sum() / (true * true).sum()
    assert least <= kept <= 1.02, kept
    assert np.abs(slope(h)[1 if axis else 0]).max() < 1e-6               # nothing across


def test_a_cliff_has_no_false_rim():
    h = np.zeros((32, 32))
    h[:, 16:] = 1
    g = slope(h)[0][8]
    assert (g[1:15] == 0).all() and (g[17:31] == 0).all()                 # level ground stays level right up to the cliff
    assert g[15] == g[16] == 0.5                                         # and the cliff is shared by the two texels at it


def test_a_plane_and_a_ridge():
    x = np.minimum(np.arange(64), 63 - np.arange(64)).astype(np.float64)  # up with slope 1, down with slope 1
    g = slope(np.tile(x, (64, 1)))[0][5]
    np.testing.assert_allclose(g[4:28], 1, atol=1e-5)
    np.testing.assert_allclose(g[36:60], -1, atol=1e-5)
    assert np.abs(g).max() < 1 + 1e-5                                      # nowhere steeper than the surface is


def test_slanted_fine_detail_is_not_smoothed_away():
    """A wave of 4 x 4 texels on the diagonal: a filter that smooths across (Scharr) keeps 40 % of its slope, this one 64 %."""
    y, x = np.mgrid[0:64, 0:64].astype(np.float64)
    k = 2 * np.pi / 4
    g, true = slope(np.sin(k * (x + y)))[0], k * np.cos(k * (x + y))
    assert (g * true).sum() / (true * true).sum() > 0.6


# --------------------------------------------------------------------------- a smaller surface reflects like the full one


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _radiance(m, light, eye):
    """The preview's own OpenPBR on the maps of a surface: linear radiance per texel."""
    from patina.preview import openpbr
    from patina.preview.hdri import build_brdf_lut

    n, r = np.asarray(m["normal"], float), np.asarray(m["roughness"], float)
    v, li = (np.broadcast_to(_unit(np.array(d, float)), n.shape) for d in (eye, light))
    lut = openpbr.lookup(build_brdf_lut(), np.clip((n * v).sum(-1), 0, 1), r)
    return openpbr.direct(np.asarray(m["albedo"], float), np.asarray(m["metallic"], float), r, lut, n, v, li)


def _surface(kind, n=128):
    rng = np.random.default_rng(4)
    s = rng.normal(size=(n, n, 2)) * {"gloss": 0.15, "matte": 0.3, "metal spots": 0.02, "level": 0.0}[kind]
    m = {"albedo": np.full((n, n, 3), 0.18), "normal": _unit(np.dstack([-s, np.ones((n, n))])), "metallic": np.zeros((n, n)),
         "roughness": np.full((n, n), {"gloss": 0.15, "matte": 0.9, "metal spots": 0.85, "level": 0.3}[kind])}
    if kind == "metal spots":
        spot = rng.random((n, n)) < 0.1
        m["albedo"][spot], m["roughness"][spot], m["metallic"][spot] = 0.6, 0.3, 1.0
    return m


# light and eye around the highlight and away from it
VIEWS = [((0, .6 + d, .8), (0, -.6, .8)) for d in (-.3, 0, .3)] + [((.7, 0, .7), (0, 0, 1)), ((0, -.5, .9), (0, -.6, .8))]


@pytest.mark.parametrize("kind, before, now", [("gloss", 2.0, 0.15), ("metal spots", 0.45, 0.3), ("matte", 0.03, 0.03), ("level", 1e-6, 1e-6)])
def test_a_shrunk_surface_reflects_like_the_full_one(kind, before, now):
    """Truth: the full-size surface shaded, then averaged. ``before``: what averaging every map on its own gives. Sharp metal spots
    in a matte surface make two highlights; a texel has one roughness, so half of that error stays."""
    from patina.tex.reference.surface import box_down, shrink

    m = _surface(kind)
    own = {k: box_down(v, 16) for k, v in m.items()}
    own["normal"] = _unit(own["normal"])
    small = shrink(m, 16)
    err = lambda x: np.mean([abs(_radiance(x, *d).mean() / _radiance(m, *d).mean() - 1) for d in VIEWS])  # noqa: E731
    assert err(small) <= now, err(small)
    if before > now:
        assert err(own) > before, err(own)               # the fault this guards against is real
    if kind == "matte":
        assert np.abs(small["roughness"] - 0.9).max() < 0.03   # matte stays matte
    if kind == "level":
        np.testing.assert_allclose(small["roughness"], 0.3, atol=1e-12)


def test_shrinking_keeps_colour_and_metal_light():
    """Half bright metal, half dark paint: diffuse and mirrored light of the pair, in brightness, and the total in every channel."""
    from patina.tex.reference.surface import LUMA, shrink

    a = np.zeros((2, 2, 3))
    a[:, 0], a[:, 1] = (0.9, 0.7, 0.4), (0.05, 0.02, 0.01)
    metal = np.array([[1.0, 0.0]] * 2)
    s = shrink({"albedo": a, "normal": np.dstack([np.zeros((2, 2, 2)), np.ones((2, 2))]), "roughness": np.full((2, 2), 0.5), "metallic": metal})
    A, M = s["albedo"][0, 0], s["metallic"][0, 0]
    np.testing.assert_allclose(A, a.mean((0, 1)), atol=1e-9)
    assert M * (A @ LUMA) == pytest.approx((metal[..., None] * a).mean((0, 1)) @ LUMA, rel=0.01)


def test_shrinking_twice_is_shrinking_once():
    from patina.tex.reference.surface import box_down, surface_maps, surface_sum

    m = _surface("metal spots", 64)
    s = surface_sum(m["albedo"], np.ones((64, 64)), m["normal"], m["roughness"], m["metallic"])
    a, b = surface_maps(box_down(box_down(s, 2), 4)), surface_maps(box_down(s, 8))
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=1e-12, err_msg=k)


def test_transparent_texels_lend_no_colour():
    from patina.tex.reference.surface import shrink

    m = _surface("level", 2)
    m["albedo"][0] = (0, 1, 0)
    m["opacity"] = np.array([[0.0, 0.0], [1.0, 1.0]])
    s = shrink(m)
    np.testing.assert_allclose(s["albedo"][0, 0], 0.18, atol=3e-3)
    assert s["opacity"][0, 0] == pytest.approx(0.5, abs=1e-6)


def open_sky(height, relief, radius):
    """ao() of a height in tile widths x relief, at a radius given as a fraction of the tile."""
    from types import SimpleNamespace

    from patina.tex.reference.ao import ao

    n = height.shape[0]
    return ao(SimpleNamespace(size=(n, n), seed=0, wrap=True), {"height": height.astype(np.float32)},
              {"relief": relief, "radius": radius * n})["out"]


def test_ao_of_a_trench_as_deep_as_half_its_width():
    """An endless trench, seen from the middle of its floor with walls at 45 degrees: the share of a cloudy sky that is left is
    1 / sqrt(2), a textbook answer (the cosine of the walls' angle)."""
    n = 256
    for w in (12, 16, 20):
        h = np.ones((n, n))
        h[:, n // 2 - w:n // 2 + w] = 0
        got = open_sky(h, w / n, 0.2)[n // 2, n // 2 - 1:n // 2 + 1].mean()
        assert got == pytest.approx(2 ** -0.5, abs=0.04), w         # 8 directions, and walls that lean over one texel


def test_ao_on_a_slope():
    """A slope of angle a sees (1 + cos a) / 2 of the sky."""
    n = 128
    x = np.minimum(np.arange(n), n - np.arange(n)).astype(np.float64)       # up and down again with slope 1 per texel
    for slope_ in (0.25, 1.0, 3.0):
        got = open_sky(np.tile(x, (n, 1)), slope_ / n, 0.1)[5, 32]
        assert got == pytest.approx((1 + 1 / np.hypot(1, slope_)) / 2, abs=0.03), slope_


def test_ao_of_a_thin_groove_does_not_depend_on_the_radius():
    """A groove of 3 texels every 32: looking further finds nothing that stands higher, so it must not get lighter."""
    n = 512
    h = np.ones((n, n))
    for k in range(3):
        h[:, k::32] = 0
    got = [float(open_sky(h, 3 / n, r)[100, 33]) for r in (0.005, 0.01, 0.02, 0.05, 0.1, 0.25)]
    # the wall rises between 1 and 2 texels from the middle: at 2 it stands 3 high
    assert got == pytest.approx([1 / np.hypot(1, 1.5)] * 6, abs=0.05)
