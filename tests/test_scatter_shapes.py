"""scatter's shapes, clean and natural (outline=), and its stamp-local uv output. The generated property tests fuzz the shape enum; these check each shape against the
reference with many stamps, that uv turns with each stamp, and that the per-stamp shapes vary."""

import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P
from patina.tex.reference import scatter as SC

N = 128
NEW = ("leaf", "pebble", "chip", "footprint")


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def both(ev, params, n=N):
    d = get_registry().lookup("scatter")
    full = d.full_params(params)
    got = P.run_node(ev, d, full, {}, (n, n))
    ctx = P._ctx((n, n))
    want = SC.scatter(ctx, {}, d.kernel_values(full, ctx))
    return got, want


@pytest.mark.parametrize("shape", NEW)
@pytest.mark.parametrize("profile", ["flat", "dome", "cone"])
def test_new_shapes_match_reference(ev, shape, profile):
    got, want = both(ev, {"count": 60, "size": 0.06, "shape": shape, "profile": profile,
                          "aspect": 0.4, "seed": 5})
    assert np.abs(got["height"] - want["height"]).max() <= 1e-3
    assert (got["id"] != want["id"]).mean() <= 1e-3
    same = got["id"] == want["id"]
    assert np.abs(got["uv"] - want["uv"])[same].max() <= 1e-3
    assert (got["height"] > 0.5).mean() > 0.02


def test_uv_turns_with_each_stamp(ev):
    # one big stamp per test, angle 30 degrees: uv.x grows along (cos 30, sin 30) in texels
    got, _ = both(ev, {"count": 1, "size": 0.2, "shape": "disc", "angle": 30, "angle_spread": 0,
                       "scale": (1, 1), "profile": "flat", "seed": 2})
    m = got["id"] > 0
    ys, xs = np.nonzero(m)
    u = got["uv"][..., 0][m]
    v = got["uv"][..., 1][m]
    # least squares: u = a x + b y + c
    A = np.stack([xs, ys, np.ones_like(xs)], -1).astype(np.float64)
    a, b, _ = np.linalg.lstsq(A, u, rcond=None)[0]
    ang = np.degrees(np.arctan2(b, a))
    assert abs(ang - 30) < 0.5
    hl = 0.2 * N
    assert abs(np.hypot(a, b) * hl - 1) < 0.01
    assert np.abs(u).max() <= 1.1 and np.abs(v).max() <= 1.1
    assert np.all(got["uv"][~m] == 0)


@pytest.mark.parametrize("shape", ["pebble", "chip"])
def test_per_stamp_shapes_differ(ev, shape):
    got, _ = both(ev, {"count": 16, "evenness": 1.0, "size": 0.05, "shape": shape, "scale": (1, 1),
                       "angle_spread": 0, "profile": "flat", "softness": 0.0, "seed": 3})
    ids = got["id"]
    areas = np.bincount(ids[got["height"] > 0.5].ravel())[1:]
    areas = areas[areas > 0]
    assert len(areas) >= 12
    assert areas.std() / areas.mean() > 0.08          # same size, different outlines


def test_leaf_aspect_sets_width(ev):
    thin, _ = both(ev, {"count": 20, "size": 0.06, "shape": "leaf", "aspect": 0.2, "profile": "flat",
                        "seed": 1})
    wide, _ = both(ev, {"count": 20, "size": 0.06, "shape": "leaf", "aspect": 0.5, "profile": "flat",
                        "seed": 1})
    assert (wide["height"] > 0.5).mean() > 1.8 * (thin["height"] > 0.5).mean()


# ---------------------------------------------------------------- outline = natural


@pytest.mark.parametrize("shape", SC.STAMP_SHAPES)
@pytest.mark.parametrize("profile", SC.PROFILES)
def test_natural_shapes_match_reference(ev, shape, profile):
    for rough in (0.2, 1.0):
        got, want = both(ev, {"count": 24, "size": 0.12, "aspect": 0.3, "shape": shape, "profile": profile, "outline": "natural",
                              "rough": rough, "seed": 4})
        assert np.abs(got["height"] - want["height"]).max() <= 4e-4
        same = got["id"] == want["id"]
        assert same.mean() > 0.999
        assert np.abs(got["uv"] - want["uv"])[same].max() <= 1e-3


def test_auto_keeps_made_shapes_exact(ev):
    for shape in ("disc", "square", "star"):
        auto, _ = both(ev, {"count": 20, "size": 0.06, "shape": shape, "seed": 1})
        clean, _ = both(ev, {"count": 20, "size": 0.06, "shape": shape, "seed": 1, "outline": "clean"})
        assert np.array_equal(auto["height"], clean["height"])
    auto, _ = both(ev, {"count": 20, "size": 0.06, "shape": "chip", "seed": 1})
    clean, _ = both(ev, {"count": 20, "size": 0.06, "shape": "chip", "seed": 1, "outline": "clean"})
    zero, _ = both(ev, {"count": 20, "size": 0.06, "shape": "chip", "seed": 1, "rough": 0})
    assert np.abs(auto["height"] - clean["height"]).max() > 0.2
    assert np.array_equal(zero["height"], clean["height"])


def test_natural_stamps_stay_inside_their_reach():
    """The bucket grid and the shader cut a stamp off at natural_reach: no shape may be cut."""
    t = np.linspace(-2.2, 2.2, 67, dtype=np.float32)
    x, y = np.meshgrid(t, t)
    r = np.hypot(x, y)
    for shape in SC.STAMP_SHAPES:
        for k in (0.1, 1.0, 2.0):
            far = max(float(r[SC.natural_stamp(shape, "dome", x, y, np.float32(0.4), np.float32(40), 991, i, np.float32(k))[0] <= 0]
                            .max(initial=0)) for i in range(300))
            assert far <= SC.natural_reach(shape, k), (shape, k, far)


@pytest.mark.parametrize("shape", SC.STAMP_SHAPES)
def test_points_wrap(ev, shape):
    """Marks shifted by half a tile give the picture rolled by half a tile: natural marks cross the border unbroken."""
    d = get_registry().lookup("points")
    pos = np.random.default_rng(3).uniform(0, 1, (200, 2))
    pos[:20, 0] = 0.001
    a, b = (P.run_node(ev, d, d.full_params({"positions": tuple(map(tuple, q)), "shape": shape, "size": 0.03, "aspect": 0.3,
                                             "angle_spread": 360, "profile": "cone", "outline": "natural"}), {}, (256, 256)) for q in (pos, (pos + 0.5) % 1.0))
    assert np.array_equal(np.roll(a["id"], (128, 128), (0, 1)), b["id"])
    for o in ("height", "uv"):
        assert np.abs(np.roll(a[o], (128, 128), (0, 1)) - b[o]).max() < 1e-3


def test_natural_stamps_cover_what_exact_ones_do(ev):
    """A recipe's thresholds keep their meaning: about the same ground covered and the same peak height."""
    for shape in ("chip", "pebble", "leaf", "footprint", "line", "disc"):
        for profile in ("dome", "cone"):
            p = {"count": 64, "evenness": 1.0, "size": 0.055, "shape": shape, "profile": profile, "scale": (1, 1), "value": (1, 1),
                 "aspect": 0.35, "seed": 3}
            nat, cln = (both(ev, {**p, "outline": o}, 256)[0]["height"] for o in ("natural", "clean"))
            assert 0.8 < (nat > 0.05).mean() / (cln > 0.05).mean() < 1.25, (shape, profile)
            assert nat.max() > 0.85, (shape, profile, nat.max())


def test_natural_chip_has_faces_and_grain(ev):
    """A clean chip is a few exact planes: almost no curvature anywhere. A natural one has relief of its own at every size, yet
    keeps the area and the height a recipe counts on."""
    p = {"count": 16, "evenness": 1.0, "size": 0.1, "shape": "chip", "scale": (1, 1), "value": (1, 1),
         "profile": "cone", "seed": 3}
    nat, _ = both(ev, p, 256)
    cln, _ = both(ev, {**p, "outline": "clean"}, 256)

    def bends(o):
        h = o["height"]
        lap = np.abs(4 * h - sum(np.roll(h, s, a) for a in (0, 1) for s in (-1, 1)))
        return float((lap[h > 0.2] > 2e-3).mean())

    assert bends(nat) > 0.7 > bends(cln)
    assert 0.8 < (nat["height"] > 0.05).mean() / (cln["height"] > 0.05).mean() < 1.5
    assert nat["height"].max() > 0.75
