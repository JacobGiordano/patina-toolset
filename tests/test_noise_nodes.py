"""Node-specific tests for the noise nodes.

What the generated property tests cannot see:
- white_noise is the same per cell at every resolution;
- worley: f1 <= f2 everywhere, id constant inside a cell;
- fbm modes against hand-computed values from the basis nodes;
- periodicity of lattice noises whose slope depends on the lattice phase
  (the generic seam check is skipped for them, see PHASE_SEAM_REASON);
- warp: roll invariance with its optional inputs bound, seam of the
  built-in path, identity at amount 0, slope direction.
"""

import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P
from patina.tex.reference import rng as R
from patina.tex.reference.aniso_noise import streaks_at
from patina.tex.reference.fbm import basis_octave, perlin_at, perlin_tilted, value_tilted
from patina.tex.reference.value_noise import INTERPS, value_at
from patina.tex.reference.worley import worley_at

REG = get_registry()


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def render(ev, name, params=None, inputs=None, size=128, seed=P.DEFAULT_SEED):
    d = REG.lookup(name)
    return P.run_node(ev, d, d.full_params(params or {}), inputs or {}, (size, size), seed=seed)


# --------------------------------------------------------------------- white_noise


def test_white_noise_same_cells_at_every_resolution(ev):
    small = render(ev, "white_noise", {"cells": 64, "seed": 5}, size=128)["out"]
    for size in (256, 512):
        big = render(ev, "white_noise", {"cells": 64, "seed": 5}, size=size)["out"]
        f = size // 128
        assert np.array_equal(big, np.repeat(np.repeat(small, f, 0), f, 1))


def test_white_noise_is_uniform_and_uncorrelated(ev):
    a = render(ev, "white_noise", {"cells": 256}, size=256)["out"]
    hist, _ = np.histogram(a, bins=8, range=(0, 1))
    assert hist.min() > 0.9 * a.size / 8 and hist.max() < 1.1 * a.size / 8
    assert abs(np.corrcoef(a[:, :-1].ravel(), a[:, 1:].ravel())[0, 1]) < 0.03
    assert abs(np.corrcoef(a[:-1].ravel(), a[1:].ravel())[0, 1]) < 0.03


# --------------------------------------------------------------------- worley


WORLEY_CASES = [
    {"scale": 8},
    {"scale": 5, "jitter": 0.0, "metric": "manhattan", "seed": 3},
    {"scale": 12, "jitter": 0.4, "metric": "chebyshev", "seed": 9},
    {"scale": 3, "jitter": 1.0, "metric": "euclid", "seed": 1},
    {"scale": 1, "jitter": 0.7, "metric": "manhattan", "seed": 2},
]


@pytest.mark.parametrize("params", WORLEY_CASES)
def test_worley_f1_le_f2_and_id_constant_in_cells(ev, params):
    size = 128
    out = render(ev, "worley", params, size=size)
    f1, f2, ident = (out[k].astype(np.float64) for k in ("f1", "f2", "id"))
    assert (f1 <= f2).all()
    scale = params["scale"]
    # Two 4-neighbours with different ids lie on either side of a cell border,
    # where f2 - f1 = 0. Each distance changes by at most 1.0607 per cell (manhattan:
    # sqrt 2 * 0.75; euclid and chebyshev: 1), so f2 - f1 by at most twice that, and
    # neighbours are scale / size cells apart.
    edge = 2.0 * 1.0607 * scale / size * 1.01 + 1e-5
    gap = f2 - f1
    for axis in (0, 1):
        diff = np.roll(ident, -1, axis=axis) != ident
        near = np.minimum(gap, np.roll(gap, -1, axis=axis))
        assert (near[diff] <= edge).all(), (axis, near[diff].max(), edge)
    assert len(np.unique(ident)) <= scale * scale
    assert (gap > 2 * edge).any()


@pytest.mark.parametrize("metric", ["euclid", "manhattan", "chebyshev"])
def test_worley_metrics_stay_in_unit_range(ev, metric):
    """f1 and edge: 99.9% of texels <= 1 for every metric and jitter (no clipped white areas)."""
    for jitter in (1.0, 0.5, 0.0):
        f1, edge = [], []
        for seed in range(4):
            out = render(ev, "worley", {"scale": 8, "jitter": jitter, "metric": metric, "seed": seed},
                         size=256)
            f1.append(out["f1"])
            edge.append(out["edge"])
            assert np.array_equal(out["edge"], out["f2"] - out["f1"])
        assert np.percentile(np.concatenate(f1), 99.9) <= 1.0, (jitter, np.percentile(f1, 99.9))
        assert np.percentile(np.concatenate(edge), 99.9) <= 1.0, (jitter, np.percentile(edge, 99.9))
        assert np.percentile(np.concatenate(f1), 50) > 0.25  # and not squashed towards 0


@pytest.mark.parametrize("params", WORLEY_CASES)
def test_worley_border_is_straight_line_distance_to_own_cell(ev, params):
    """border: 0 at the id changes, grows by at most one cell width per cell inside a cell (a distance),
    in [0, 1]. Euclid: the distance to the bisector with point j is (dj^2 - f1^2) / (2 |pj - p1|) and
    dj + f1 >= |pj - p1|, so border >= (f2 - f1) / 2 (clamped at 1)."""
    size = 128
    out = render(ev, "worley", params, size=size)
    border, ident = out["border"].astype(np.float64), out["id"]
    assert (border >= 0).all() and (border <= 1).all()
    step = params["scale"] / size * 1.01 + 1e-5
    for axis in (0, 1):
        diff = np.roll(ident, -1, axis=axis) != ident
        near = np.minimum(border, np.roll(border, -1, axis=axis))
        assert (near[diff] <= step).all(), (axis, near[diff].max(), step)
        same = ~diff
        assert (np.abs(np.roll(border, -1, axis=axis) - border)[same] <= step).all()
    if params.get("metric", "euclid") == "euclid":
        assert (border >= np.minimum(out["edge"] / 2, 1.0) - 1e-5).all()
    assert (border > 4 * step).any()


def test_worley_new_border_leaves_other_outputs_unchanged(ev):
    """Adding border did not move f1/f2/id/edge: they still match the numpy reference worley_at."""
    from patina.tex.reference.value_noise import lattice_coord, lattice_offset
    size, f = 64, 6
    out = render(ev, "worley", {"scale": f, "seed": 4}, size=size)
    s = R.hash_seed(P.DEFAULT_SEED, 4)
    ox, oy = lattice_offset(s)
    U, V = np.meshgrid(lattice_coord(size, f, ox), lattice_coord(size, f, oy), indexing="xy")
    f1, f2, ident = worley_at(s, U, V, f, 1.0, "euclid")
    assert np.allclose(out["f1"], f1, atol=1e-5) and np.allclose(out["f2"], f2, atol=1e-5)
    assert np.array_equal(out["id"], ident)


def test_worley_scale_above_256(ev):
    """The scale cap was only a range limit: 1024 cells render, tile and keep f1 <= f2."""
    out = render(ev, "worley", {"scale": 1024, "seed": 2}, size=256)
    assert (out["f1"] <= out["f2"]).all() and np.isfinite(out["border"]).all()


# --------------------------------------------------------------------- fbm


def _octave0(ev, basis, freq, seed, size=128):
    """Signed octave-0 noise n in [-1, 1]: the worley node itself (GPU), or the perlin/value
    maths on the tilted lattice (reference helpers, not fbm_sum)."""
    if basis == "worley":
        p = np.minimum(render(ev, "worley", {"scale": freq, "seed": seed}, size=size)["f1"], 1.0)
        return 2.0 * p.astype(np.float64) - 1.0
    s = R.hash_seed(P.DEFAULT_SEED, seed)
    return basis_octave(basis, s, 0, size, size, freq).astype(np.float64)


@pytest.mark.parametrize("basis", ["perlin", "value", "worley"])
def test_fbm_one_octave_hand_computed(ev, basis):
    for freq, seed in ((4, 0), (7, 11)):
        n = _octave0(ev, basis, freq, seed)
        t = np.abs(n)
        want = {"fbm": 0.5 + 0.5 * n, "turbulence": t, "billow": t * (2 - t),
                "ridged": (1 - t) ** 2}
        for mode, w in want.items():
            got = render(ev, "fbm", {"basis": basis, "freq": freq, "octaves": 1, "gain": 0.37,
                                     "mode": mode, "seed": seed})["out"]
            assert np.abs(got - w).max() < 3e-5, (basis, mode, np.abs(got - w).max())


@pytest.mark.parametrize("basis", ["perlin", "value", "worley"])
def test_fbm_two_octaves_hand_computed(ev, basis):
    size, freq, seed, gain = 128, 4, 21, 0.6
    n0 = _octave0(ev, basis, freq, seed)
    s = R.hash_seed(P.DEFAULT_SEED, seed)
    n1 = basis_octave(basis, R.hash_seed(s, 1), 1, size, size, freq * 2).astype(np.float64)
    a1 = gain  # octave 1 (8, tilted about 18 cells, over 128 texels) has band weight 1
    t0, t1 = np.abs(n0), np.abs(n1)
    r0 = (1 - t0) ** 2
    r1 = (1 - t1) ** 2 * np.clip(2 * r0, 0, 1)
    want = {
        "fbm": 0.5 + 0.5 * (n0 + a1 * n1) / (1 + a1),
        "turbulence": (t0 + a1 * t1) / (1 + a1),
        "billow": (t0 * (2 - t0) + a1 * t1 * (2 - t1)) / (1 + a1),
        "ridged": (r0 + a1 * r1) / (1 + a1),
    }
    for mode, w in want.items():
        got = render(ev, "fbm", {"basis": basis, "freq": freq, "octaves": 2, "gain": gain,
                                 "mode": mode, "seed": seed}, size=size)["out"]
        assert np.abs(got - w).max() < 3e-5, (basis, mode, np.abs(got - w).max())


def test_fbm_faded_octaves_keep_the_level(ev):
    """Octaves finer than the render fade out; the mean stays where it was."""
    p = {"freq": 16, "octaves": 8, "mode": "turbulence", "seed": 4}
    lo = render(ev, "fbm", p, size=64)["out"]
    hi = render(ev, "fbm", p, size=512)["out"]
    assert abs(float(lo.mean()) - float(hi.mean())) < 0.03


# --------------------------------------------------------------------- periodicity


def test_lattice_helpers_are_exactly_periodic():
    rs = np.random.default_rng(3)
    U = (rs.random(500) * 40).astype(np.float32)
    V = (rs.random(500) * 40).astype(np.float32)
    s = 0xC0FFEE
    for f in (1, 3, 8, 13):
        fx, fy = np.float32(f), np.float32(2 * f)
        # U + f is not exact in f32 for every U: compare the values, not the bits
        kw = {"atol": 2e-5}
        for interp in INTERPS:
            np.testing.assert_allclose(value_at(s, U, V, f, 2 * f, interp),
                                       value_at(s, U + fx, V + fy, f, 2 * f, interp), **kw)
        # tilted fbm octaves: a tile shift moves (A, B) by a period-lattice vector
        for k, (l1, l2) in ((0, ((2, -1), (1, 2))), (1, ((2, 1), (-1, 2)))):
            for (da, db) in (l1, l2):
                A2, B2 = U + np.float32(da * f), V + np.float32(db * f) + np.float32(3 * f)
                B3 = V + np.float32(3 * f)
                for fn in (perlin_tilted, value_tilted):
                    np.testing.assert_allclose(fn(s, U, B3, f, k), fn(s, A2, B2, f, k), **kw)
        np.testing.assert_allclose(perlin_at(s, U, V, f), perlin_at(s, U + fx, V + fx, f), **kw)
        np.testing.assert_allclose(streaks_at(s, U, V, f, 2 * f), streaks_at(s, U + fx, V + fy, f, 2 * f), **kw)
        for j in (0.0, 0.5, 1.0):
            for m in ("euclid", "manhattan", "chebyshev"):
                a = worley_at(s, U, V, f, j, m)
                b = worley_at(s, U + fx, V + fx, f, j, m)
                np.testing.assert_allclose(a[0], b[0], **kw)
                np.testing.assert_allclose(a[1], b[1], **kw)


def _same_phase_ok(a, period, axis):
    """Border step vs the steps at the same lattice phase (every `period` texels)."""
    a = a.astype(np.float64)
    n = a.shape[axis]
    border = np.abs(np.take(a, 0, axis=axis) - np.take(a, n - 1, axis=axis)).mean()
    same = np.array([np.abs(np.take(a, j * period, axis=axis)
                            - np.take(a, j * period - 1, axis=axis)).mean()
                     for j in range(1, n // period)])
    return border <= same.mean() + 4 * same.std() + 1e-6, (border, same.mean(), same.std())


# (node, params, cells along x (axis 1), cells along y (axis 0)); aniso rows have random
# phases along x, so there every column counts as the same phase (cells = size)
PHASE_CASES = [
    ("value_noise", {"freq": 8}, 8, 8),
    ("value_noise", {"freq": 16, "interp": "linear", "seed": 4}, 16, 16),
    ("value_noise", {"freq": 4, "interp": "linear", "seed": 9}, 4, 4),
    ("value_noise", {"freq": 8, "interp": "quintic", "seed": 5}, 8, 8),
    ("white_noise", {"cells": 32}, 32, 32),
    ("white_noise", {"cells": 8, "seed": 2}, 8, 8),
    ("worley", {"scale": 8, "jitter": 0.1}, 8, 8),
    ("worley", {"scale": 16, "jitter": 0.0, "metric": "chebyshev"}, 16, 16),
    ("aniso_noise", {"scale": (4, 64)}, 128, 64),
    ("aniso_noise", {"scale": (8, 32), "octaves": 1, "seed": 6}, 128, 32),
    ("fbm", {"basis": "value", "freq": 8, "mode": "turbulence"}, 8, 8),
    ("fbm", {"basis": "worley", "freq": 4, "mode": "ridged"}, 4, 4),
]


@pytest.mark.parametrize("name,params,cx,cy", PHASE_CASES)
def test_border_looks_like_same_phase_steps(ev, name, params, cx, cy):
    size = 128
    for o, a in render(ev, name, params, size=size).items():
        for axis, c in ((1, cx), (0, cy)):
            for deriv in (False, True):
                f = (np.roll(a, -1, axis=axis) - a) if deriv else a
                ok, why = _same_phase_ok(f, size // c, axis)
                assert ok, (name, params, o, axis, deriv, why)


# --------------------------------------------------------------------- warp


def _warp_inputs(size, rs, by=True, slope=True):
    ins = {"x": rs.random((size, size), dtype=np.float32)}
    if by:
        ins["by"] = rs.random((size, size, 2), dtype=np.float32) * 2 - 1
    if slope:
        ins["by_slope"] = P.smooth_input("Gray", (size, size), salt=3)
    return ins


@pytest.mark.parametrize("by,slope", [(True, False), (False, True), (True, True)])
def test_warp_roll_with_bound_inputs(ev, by, slope):
    rs = np.random.default_rng(5)
    size = 64
    ins = _warp_inputs(size, rs, by, slope)
    params = {"amount": 0.07, "seed": 3}
    base = render(ev, "warp", params, ins, size=size)["out"]
    for shift in ((5, 17), (32, 3)):
        rolled = {k: np.roll(v, shift, axis=(0, 1)) for k, v in ins.items()}
        got = render(ev, "warp", params, rolled, size=size)["out"]
        assert np.abs(got - np.roll(base, shift, axis=(0, 1))).max() < 1e-5


def test_warp_builtin_noise_tiles(ev):
    size = 128
    x = P.smooth_input("Gray", (size, size), salt=1)
    for params in ({}, {"amount": 0.2, "freq": 3, "octaves": 4, "seed": 8}):
        a = render(ev, "warp", params, {"x": x}, size=size)["out"].astype(np.float64)
        for axis in (0, 1):
            for deriv in (False, True):
                f = (np.roll(a, -1, axis=axis) - a) if deriv else a
                seam, inner = P._seam_ratio(f, axis)
                assert seam <= 1.5 * inner + 1e-6, (params, axis, deriv, seam, inner)


def test_warp_zero_amount_is_identity(ev):
    rs = np.random.default_rng(2)
    for bound in (False, True):
        ins = _warp_inputs(64, rs, by=bound, slope=bound)
        got = render(ev, "warp", {"amount": 0.0}, ins, size=64)["out"]
        assert np.array_equal(got, ins["x"])


def test_warp_slope_moves_downhill(ev):
    """Lines where by_slope rises move left (downhill), where it falls move right."""
    size = 128
    u = (np.arange(size) + 0.5) / size
    ramp = np.tile(0.5 + 0.1 * np.sin(2 * np.pi * u), (size, 1)).astype(np.float32)
    x = np.zeros((size, size), np.float32)
    x[:, 0] = 1.0   # ramp rising here
    x[:, 64] = 1.0  # ramp falling here
    got = render(ev, "warp", {"amount": 3 / size}, {"x": x, "by_slope": ramp}, size=size)["out"]
    row = got[10]
    assert row[0] < 0.5 and row[123:127].max() > 0.5
    assert row[64] < 0.5 and row[65:69].max() > 0.5
