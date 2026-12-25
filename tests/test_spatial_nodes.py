"""Node-specific checks for the spatial / height / distance nodes, where the
generated property tests are blind (tests/test_node_properties.py covers the rest)."""

import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P
from patina.tex.reference import rng as R


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def run(ev, name, inputs, size, **params):
    d = get_registry().lookup(name)
    return P.run_node(ev, d, d.full_params(params), inputs, (size, size))


def coords(n):
    u = (np.arange(n) + 0.5) / n
    return np.meshgrid(u, u, indexing="xy")


def dome(n, r=0.25):
    """A raised spherical cap of radius r (tile widths) in the middle of the tile."""
    U, V = coords(n)
    d2 = (U - 0.5) ** 2 + (V - 0.5) ** 2
    return np.sqrt(np.maximum(r * r - d2, 0.0)).astype(np.float32) / r


def discs(n):
    """A few hard discs, one across the tile corner (wraps)."""
    U, V = coords(n)
    m = np.zeros((n, n), dtype=np.float32)
    for cx, cy, r in ((0.3, 0.3, 0.12), (0.7, 0.6, 0.18), (0.02, 0.95, 0.1)):
        dx = (U - cx + 0.5) % 1.0 - 0.5
        dy = (V - cy + 0.5) % 1.0 - 0.5
        m[dx * dx + dy * dy < r * r] = 1.0
    return m


# ---------------------------------------------------------------- normals

@pytest.mark.parametrize("conv", ["gl", "dx"])
def test_dome_normals_point_outwards(ev, conv):
    n = 128
    out = run(ev, "normal_from_height", {"height": dome(n)}, n, relief=0.1, convention=conv)["out"]
    c = n // 2
    right, left = out[c, c + 20], out[c, c - 20]
    top, bottom = out[c - 20, c], out[c + 20, c]   # row 0 is the top of the image
    assert right[0] > 0.6 and left[0] < 0.4            # red bright on the right
    assert abs(top[0] - 0.5) < 0.02 and abs(right[1] - 0.5) < 0.02
    if conv == "gl":
        assert top[1] > 0.6 and bottom[1] < 0.4        # green bright on top
    else:
        assert bottom[1] > 0.6 and top[1] < 0.4        # green bright at the bottom
    flat = out[2, 2]
    assert np.allclose(flat[:3], [0.5, 0.5, 1.0], atol=1e-6)


def test_normal_strength_is_resolution_independent(ev):
    a = run(ev, "normal_from_height", {"height": dome(128)}, 128, relief=0.1)["out"]
    b = run(ev, "normal_from_height", {"height": dome(512)}, 512, relief=0.1)["out"]
    b4 = P.box_down(b, 4)
    # compare away from the dome rim, where the slope is steep and unresolved at 128
    U, V = coords(128)
    inner = (U - 0.5) ** 2 + (V - 0.5) ** 2 < 0.2 ** 2
    assert np.abs(a[inner, :3] - b4[inner, :3]).max() < 0.01


# ---------------------------------------------------------------- AO

def test_ao_flat_is_one(ev):
    out = run(ev, "ao", {"height": np.full((64, 64), 0.4, np.float32)}, 64)["out"]
    assert np.all(out == 1.0)


def test_ao_darkens_creases_not_flat_or_peaks(ev):
    n = 128
    U, V = coords(n)
    groove = np.minimum(np.abs(U - 0.5) * 8, 1.0).astype(np.float32)   # V-shaped trench at u = 0.5
    out = run(ev, "ao", {"height": groove}, n, relief=0.05, radius=0.05)["out"]
    # sides that rise 0.4 per unit hide 1 - 1 / sqrt(1 + 0.4^2) of the sky from the bottom
    assert out[:, n // 2].mean() == pytest.approx(1 / np.hypot(1, 0.4), abs=0.02)
    assert out[:, 5].min() > 0.999                           # flat plateau is open
    assert out[:, n // 2].mean() < out[:, n // 2 + 8].mean() < 1.0   # darker the deeper


# ---------------------------------------------------------------- distance (JFA)

def brute_periodic_distance(mask):
    """Exact periodic distance (texels) to the nearest texel with mask >= 0.5."""
    n = mask.shape[0]
    on = mask >= 0.5
    # nearest seed of an off texel is always a boundary seed
    nb = np.zeros_like(on)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        nb |= ~np.roll(on, (dy, dx), axis=(0, 1))
    sy, sx = np.nonzero(on & nb)
    Y, X = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    best = np.full(n * n, np.inf)
    py, px = Y.ravel(), X.ravel()
    for i in range(0, len(sy), 256):
        dy = np.abs(py[:, None] - sy[None, i:i + 256])
        dx = np.abs(px[:, None] - sx[None, i:i + 256])
        dy = np.minimum(dy, n - dy)
        dx = np.minimum(dx, n - dx)
        best = np.minimum(best, np.sqrt(dx * dx + dy * dy).min(axis=1))
    d = best.reshape(n, n)
    d[on] = 0.0
    return d


@pytest.mark.parametrize("which", ["discs", "noise"])
def test_jfa_within_one_texel_of_brute_force(ev, which):
    n = 128
    if which == "discs":
        m = discs(n)
    else:
        m = (np.random.default_rng(3).random((n, n)) > 0.997).astype(np.float32)  # sparse dots
    got = run(ev, "distance", {"mask": m}, n)["out"] * n
    want = brute_periodic_distance(m)
    assert np.abs(got - want).max() <= 1.0
    assert np.abs(got - want).mean() < 0.05


def test_distance_off_and_bevel(ev):
    n = 128
    m = discs(n)
    off = run(ev, "distance", {"mask": m}, n, target="off")["out"]
    assert np.all(off[m < 0.5] == 0) and off[m >= 0.5].min() > 0
    b = run(ev, "bevel", {"mask": m}, n, width=0.05, profile="linear")["out"]
    assert np.all(b[m < 0.5] == 0)
    assert b.max() == 1.0          # centres of the big discs reach full height
    # ramp: 0.05 tile = 6.4 texels; one texel in from the edge is low, the middle is 1
    assert 0 < b[m >= 0.5].min() < 0.2


# ---------------------------------------------------------------- morphology

def test_erode_dilate_duality(ev):
    x = np.random.default_rng(4).random((64, 64), dtype=np.float32)
    e = run(ev, "erode", {"x": 1.0 - x}, 64, radius=0.05)["out"]
    d = run(ev, "dilate", {"x": x}, 64, radius=0.05)["out"]
    assert np.abs(e - (1.0 - d)).max() < 1e-6


def test_erode_dilate_bracket_the_mask(ev):
    n = 128
    m = discs(n)
    e = run(ev, "erode", {"x": m}, n, radius=0.05)["out"]
    d = run(ev, "dilate", {"x": m}, n, radius=0.05)["out"]
    assert e.sum() < m.sum() < d.sum()
    assert np.all(e <= m) and np.all(d >= m)


# ---------------------------------------------------------------- geometry nodes

def test_mirror_half_is_seamless_and_symmetric(ev):
    n = 64
    x = np.random.default_rng(5).random((n, n), dtype=np.float32)
    for axis in ("x", "y", "both"):
        out = run(ev, "mirror", {"x": x}, n, axis=axis, mode="half")["out"]
        if axis in ("x", "both"):
            assert np.array_equal(out, out[:, ::-1])
            assert np.array_equal(out[:, 0], out[:, -1])      # seam step is zero
        if axis in ("y", "both"):
            assert np.array_equal(out, out[::-1, :])
    f = run(ev, "mirror", {"x": x}, n, axis="x", mode="flip")["out"]
    assert np.array_equal(f, x[:, ::-1])


def test_rotate90_turns_the_shift(ev):
    n = 64
    x = np.random.default_rng(6).random((n, n), dtype=np.float32)
    base = run(ev, "rotate90", {"x": x}, n, turns=1)["out"]
    assert np.array_equal(base, np.rot90(x, k=-1))        # clockwise on screen
    shifted = run(ev, "rotate90", {"x": np.roll(x, (5, 9), axis=(0, 1))}, n, turns=1)["out"]
    # rows shifted down by 5 become columns shifted left by 5; columns right by 9 -> rows down by 9
    assert np.array_equal(shifted, np.roll(base, (9, -5), axis=(0, 1)))


def test_repeat_shift_rule_and_mean(ev):
    n, c = 64, 4
    x = np.random.default_rng(7).random((n, n), dtype=np.float32)
    a = run(ev, "repeat", {"x": x}, n, count=c)["out"]
    b = run(ev, "repeat", {"x": np.roll(x, (c * 3, c * 5), axis=(0, 1))}, n, count=c)["out"]
    assert np.allclose(b, np.roll(a, (3, 5), axis=(0, 1)), atol=1e-6)
    assert np.array_equal(a[: n // c, : n // c], a[n // c: 2 * n // c, : n // c])  # copies
    assert abs(a.mean() - x.mean()) < 1e-5


# ---------------------------------------------------------------- tile_random

def cell_ids(n, cells=8):
    """Gray ids as worley/tiles write them: u01 of a hash per cell."""
    U, V = coords(n)
    i = np.floor(U * cells).astype(np.uint32)
    j = np.floor(V * cells).astype(np.uint32)
    return R.u01(R.hash2(R.hash_seed(1, 2), i, j))


def test_tile_random_constant_per_id_and_res_stable(ev):
    a = run(ev, "tile_random", {"id": cell_ids(128)}, 128)
    b = run(ev, "tile_random", {"id": cell_ids(512)}, 512)
    v = a["value"]
    assert len(np.unique(v)) == len(np.unique(cell_ids(128)))
    assert np.abs(P.box_down(b["value"], 4) - v).mean() < 1e-6
    assert np.abs(P.box_down(b["color"], 4) - a["color"]).mean() < 1e-6
