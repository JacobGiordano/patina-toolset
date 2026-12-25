"""fine_detail and the holes, bumps and cracks it shares with masonry (lib/detail). What the generated node tests cannot say:
every piece has its own pattern, ``vary``, equal contrast at every size, and what a share or a width below a texel means.
The shader equals the numpy reference by the generated tests, so the library is tested on the reference alone."""

import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P
from patina.tex.reference import detail, rng

NAMES = ("tone", "tint", "height", "specks", "pits", "cracks")


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def run(ev, px=256, ids=None, **params):
    d = get_registry().lookup("fine_detail")
    return P.run_node(ev, d, d.full_params(params), {} if ids is None else {"id": ids}, (px, px))


def blocks(px=256, n=4, first=1):
    """n x n square pieces with the ids first, first + 1, ..."""
    y, x = np.mgrid[0:px, 0:px] // (px // n)
    return (first + y * n + x).astype(np.uint32)


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def test_a_piece_does_not_depend_on_its_neighbours(ev):
    """The same id at the same place looks the same whatever lies around it: nothing runs over a joint."""
    ids = blocks()
    other = np.where(ids == 6, ids, ids + 100)
    a, b = run(ev, ids=ids, cracks=0.5), run(ev, ids=other, cracks=0.5)
    for name in NAMES:
        assert np.array_equal(a[name][ids == 6], b[name][ids == 6]), name
    assert not np.array_equal(a["tone"], b["tone"])


def test_two_ids_have_nothing_in_common(ev):
    """One id over the whole tile against the next one: uncorrelated, and so are tone and tint of the same piece."""
    one, two = (run(ev, ids=np.full((256, 256), i, np.uint32), size=0.03, vary=0.0) for i in (1, 2))
    for name in ("tone", "tint", "height"):
        assert abs(corr(one[name], two[name])) < 0.05, name
    assert abs(corr(one["tone"], one["tint"])) < 0.05


def test_vary_makes_some_pieces_calm_and_some_busy(ev):
    ids = blocks(n=8)
    def spread(vary):
        tint = run(ev, ids=ids, size=0.02, vary=vary)["tint"]
        s = np.array([tint[ids == i].std() for i in np.unique(ids)])
        return s.std() / s.mean(), s.max() / s.min()
    alike, differ = spread(0.0), spread(1.0)
    assert alike[0] < 0.12 and differ[0] > 3 * alike[0] and differ[1] > 4, (alike, differ)


def test_contrast_is_equal_at_every_size(ev):
    """tint has about the same contrast in every octave from ``size`` down to two texels; fbm loses half of it per octave."""
    a = run(ev, px=1024, size=0.06)["tint"].astype(np.float64)
    bands = []
    for _ in range(5):
        h, w = a.shape
        small = a.reshape(h // 2, 2, w // 2, 2).mean((1, 3))
        bands.append((a - np.kron(small, np.ones((2, 2)))).std())
        a = small
    assert max(bands) / min(bands) < 2.0, bands


def test_parameters_at_zero_switch_their_part_off(ev):
    o = run(ev, specks=0.0, pits=0.0, cracks=0.0)
    for name in ("specks", "pits", "cracks"):
        assert o[name].max() == 0, name
    assert o["tone"].std() > 0.02


# ---- lib/detail ----------------------------------------------------------------------------------------------------

W = 1024
U, V = np.meshgrid(*[(np.arange(W, dtype=np.float32) + 0.5) / np.float32(W)] * 2)
KEY = rng.hash_seed(np.uint32(7), 1)


@pytest.mark.parametrize("make", [detail.holes, detail.bumps])
def test_share_counts_the_holes_and_bumps(make):
    none, half, all_ = (make(KEY, U, V, 32, np.float32(s), W) for s in (0.0, 0.5, 1.0))
    assert none[0].max() == 0 and none[1].max() == 0
    assert 0.35 < (half[1] > 0).mean() / (all_[1] > 0).mean() < 0.7
    for size, mask in (half, all_):
        assert np.array_equal(size > 0, mask > 0) and mask.max() <= 1
        assert (half[0] <= all_[0]).all()                       # raising the share adds some and moves none


def test_big_holes_are_deep():
    """Depth goes with the radius: the widest are several times as deep as the many small ones."""
    depth, mask = detail.holes(KEY, U, V, 16, np.float32(1), W)
    assert depth.max() > 0.35 and np.median(depth[mask > 0.99]) < 0.6 * depth.max()


def test_a_crack_below_a_texel_gets_fainter_not_lost():
    """The amount of crack goes with its width, also below a texel: small renders keep hairlines, only fainter."""
    amount = {w: detail.hairline(KEY, U, V, 6, np.float32(0.8), w, W).mean() for w in (0.25, 0.5, 1.0, 2.0)}
    assert amount[0.25] > 0
    for w in (0.25, 0.5, 1.0):
        assert 1.5 < amount[2 * w] / amount[w] < 2.6, amount
    assert detail.hairline(KEY, U, V, 6, np.float32(0), 2.0, W).max() == 0


def unevenness(mask, n=8):
    """Spread over mean of what n x n windows hold."""
    w = mask.shape[0] // n
    b = mask.reshape(n, w, n, w).mean((1, 3))
    return float(b.std() / b.mean())


def test_patchy_gathers_marks_without_adding_any(ev):
    even, some, much = (run(ev, px=512, pits=0.3, specks=0.6, patchy=p) for p in (0.0, 0.5, 1.0))
    for name in ("pits", "specks"):
        u = [unevenness(x[name]) for x in (even, some, much)]
        assert u[0] < 0.15 and u[1] > 0.3 and u[2] > u[1], (name, u)
        assert abs(some[name].mean() / even[name].mean() - 1) < 0.25, name


def test_few_cracks_are_some_cracks(ev):
    shown = [float((run(ev, px=512, cracks=c)["cracks"] > 0.2).mean()) for c in (0.0, 0.1, 0.5, 1.0)]
    assert shown[0] == 0 and shown[1] > 5e-4 and shown[1] < shown[2] < shown[3], shown


def test_grains_below_a_texel_fade_and_keep_their_mean():
    from patina.tex.reference.fine_detail import grains

    u, v = np.meshgrid((np.arange(256, dtype=np.float32) + 0.5) / 256, (np.arange(256, dtype=np.float32) + 0.5) / 256)
    full, fine = (grains(np.uint32(5), u, v, n, np.float32(0.3), np.float32(256)) for n in (64, 1024))
    assert abs(fine.mean() / full.mean() - 1) < 0.15 and fine.std() < 0.5 * full.std()


@pytest.mark.parametrize("which", ["noise", "pink"])
def test_the_shared_noise_has_no_weave(which):
    """As much of it runs along the picture's axes as in any other direction (a square grid gives a tenth more)."""
    from patina.tex.reference.fractal import noise

    n = 512
    u, v = np.meshgrid((np.arange(n, dtype=np.float32) + 0.5) / n, (np.arange(n, dtype=np.float32) + 0.5) / n)
    fy, fx = np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(n) * n, indexing="ij")
    r, a = np.hypot(fx, fy), np.degrees(np.arctan2(abs(fy), abs(fx)))
    band, axes = (r > 12) & (r < 160), (a < 10) | (a > 80)
    share = []
    for s in range(6):
        x = detail.pink(np.uint32(s * 91 + 1), u, v, 8, np.float32(n)) if which == "pink" else noise(np.uint32(s * 91 + 1), u, v, 8, np.float32(n), 6, 0.7)
        p = np.abs(np.fft.fft2(x)) ** 2 * np.maximum(r, 1) ** 2
        share.append(p[band & axes].mean() / p[band & ~axes].mean())
    assert abs(np.mean(share) - 1) < 0.06, share


def test_the_shared_noise_repeats_with_the_tile():
    from patina.tex.reference.fractal import noise

    y = np.linspace(0, 1, 97, dtype=np.float32)[None]
    for f in (1, 2, 3, 5, 16):
        a, b = (noise(np.uint32(9), np.full_like(y, e), y, f, np.float32(512), 6, 0.6) for e in (0.0, 1.0))
        assert np.abs(a - b).max() < 2e-3, f
