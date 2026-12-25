"""Node-specific checks for the pattern nodes (waves, rings, interference, gradient, shape,
tiles, planks, hex, weave, scatter, scratches) that the generated property tests
cannot see: exact wrap proofs, tile ids, edges, hex row rounding, scatter counts, angle
snapping."""

import math

import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P
from patina.tex.reference import scatter as SC
from patina.tex.reference.waves import snap_wave_vector, snapped_angle, waves_warnings

N = 128


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def render(ev, name, px=N, **params):
    d = get_registry().lookup(name)
    return P.run_node(ev, d, d.full_params(params), {}, (px, px))


# --------------------------------------------------------------------------
# Exact wrap proofs


@pytest.mark.parametrize("shape", ["sine", "triangle", "saw", "square"])
@pytest.mark.parametrize("freq,phase", [((3, 0), 0.37), ((2, -5), 0.81), ((7, 7), 0.5)])
def test_waves_tile_exactly(ev, shape, freq, phase):
    """waves at N with 2k == 2 x 2 copies of waves at N/2 with k, for any phase."""
    big = render(ev, "waves", N, shape=shape, freq=(2 * freq[0], 2 * freq[1]), phase=phase)["out"]
    small = render(ev, "waves", N // 2, shape=shape, freq=freq, phase=phase)["out"]
    assert np.abs(big - np.tile(small, (2, 2))).max() <= 1e-5


def test_gradient_linear_tiles_exactly(ev):
    big = render(ev, "gradient", N, mode="linear", freq=(2, 4), phase=0.3)["out"]
    small = render(ev, "gradient", N // 2, mode="linear", freq=(1, 2), phase=0.3)["out"]
    assert np.abs(big - np.tile(small, (2, 2))).max() <= 1e-5


@pytest.mark.parametrize("name,params", [
    ("rings", {"shape": "square", "freq": 6.0}),
    ("rings", {"shape": "sine", "freq": 11.5}),
    ("gradient", {"mode": "radial", "radius": 0.45}),
    ("shape", {"shape": "star", "size": (0.9, 0.9)}),
    ("shape", {"shape": "rectangle", "size": (0.95, 0.3), "rotation": 30.0}),
])
def test_centre_shift_is_a_roll(ev, name, params):
    """Moving the centre by half a tile equals rolling the image by half: the field wraps."""
    a = render(ev, name, center=(0.25, 0.375), **params)
    b = render(ev, name, center=(0.75, 0.875), **params)
    for o in a:
        rolled = np.roll(a[o], (N // 2, N // 2), axis=(0, 1))
        assert np.abs(b[o] - rolled).max() <= 2e-4, o


def _seam_outlier(a, axis):
    """Border column-pair step against the interior column pairs' 99th percentile."""
    steps = np.abs(np.roll(a, -1, axis=axis) - a).mean(axis=1 - axis)   # step i -> i+1
    seam = steps[-1]
    return seam, np.percentile(steps[:-1], 99)


def test_shape_mask_seam(ev):
    for params in ({}, {"shape": "star", "size": (0.98, 0.98)}, {"shape": "rectangle", "size": (1.0, 0.4)}):
        m = render(ev, "shape", **params)["mask"].astype(np.float64)
        for axis in (0, 1):
            seam, p99 = _seam_outlier(m, axis)
            assert seam <= 1.5 * p99 + 1e-6, (params, axis, seam, p99)


@pytest.mark.parametrize("name,params", [
    ("scatter", {"count": 40, "size": 0.05}),
    ("scatter", {"count": 300, "shape": "square", "angle_spread": 0.0}),
    ("scratches", {"count": 30}),
])
def test_sparse_stamps_border_is_not_an_outlier(ev, name, params):
    out = render(ev, name, **params)
    a = next(iter(out.values())).astype(np.float64)
    for axis in (0, 1):
        seam, p99 = _seam_outlier(a, axis)
        assert seam <= 1.5 * p99 + 1e-6, (axis, seam, p99)


# --------------------------------------------------------------------------
# Angle snapping


def test_snap_axis_and_diagonal():
    assert snap_wave_vector(0.0, 8) == (8, 0)
    assert snap_wave_vector(90.0, 8) == (0, 8)
    assert snap_wave_vector(180.0, 5) == (-5, 0)
    kx, ky = snap_wave_vector(45.0, 8)
    assert kx == ky and kx > 0


@pytest.mark.parametrize("angle", [-170.0, -60.0, 10.0, 30.0, 63.0, 120.0])
@pytest.mark.parametrize("cycles", [3, 10, 40])
def test_snap_is_close(angle, cycles):
    kx, ky = snap_wave_vector(angle, cycles)
    ang, mag = snapped_angle(kx, ky)
    err = abs((ang - angle + 180.0) % 360.0 - 180.0)
    # a few cycles leave few directions; many cycles snap closely
    assert err <= math.degrees(math.atan(0.5 / cycles)) * 2 + 1e-9
    assert abs(math.log(mag / cycles)) <= 0.25


def test_snap_warning_and_render(ev):
    p = get_registry().lookup("waves").full_params({"angle": 30.0, "cycles": 10})
    w = waves_warnings(p)
    assert len(w) == 1 and w[0]["code"] == "W260" and "freq=(" in w[0]["message"]
    assert waves_warnings(get_registry().lookup("waves").full_params({"angle": 90.0, "cycles": 8})) == []
    kx, ky = snap_wave_vector(30.0, 10)
    a = render(ev, "waves", angle=30.0, cycles=10)["out"]
    b = render(ev, "waves", freq=(kx, ky))["out"]
    assert np.array_equal(a, b)


# --------------------------------------------------------------------------
# Tiles family


def _components(ids):
    """Number of 4-connected wrapped regions per id value (min-label propagation)."""
    h, w = ids.shape
    lab = np.arange(h * w, dtype=np.int64).reshape(h, w)
    while True:
        new = lab.copy()
        for sh, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            nb = np.roll(lab, sh, axis=ax)
            same = np.roll(ids, sh, axis=ax) == ids
            new = np.where(same, np.minimum(new, nb), new)
        if np.array_equal(new, lab):
            break
        lab = new
    out = {}
    for v in np.unique(ids):
        out[int(v)] = len(np.unique(lab[ids == v]))
    return out


BRICKS = {"count": (4, 8), "row_offset": 0.5, "gap": 0.01, "bevel": 0.008, "height_var": 0.15, "wear": 0.4}


@pytest.mark.parametrize("name,params,ntiles", [
    ("tiles", {"count": (4, 4)}, 16),
    ("tiles", {"count": (5, 3), "row_offset": 0.3}, 15),
    ("tiles", BRICKS, 32),
    ("planks", {}, 16),
    ("hex", {}, 56),
    ("hex", {"count": (5, 5)}, 30),
])
def test_tile_ids_one_region_each(ev, name, params, ntiles):
    """Every tile has its own id, constant over one connected region (so neighbours differ)."""
    ids = render(ev, name, **params)["id"]
    comps = _components(ids)
    assert len(comps) == ntiles
    assert 0 not in comps
    assert all(n == 1 for n in comps.values()), comps


@pytest.mark.parametrize("name", ["tiles", "planks", "hex"])
def test_edge_is_one_at_borders(ev, name):
    out = render(ev, name, gap=0.03, bevel=0.0)
    ids, edge = out["id"], out["edge"]
    border = np.zeros(ids.shape, bool)
    for sh, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
        border |= np.roll(ids, sh, axis=ax) != ids
    assert border.any()
    assert edge[border].min() >= 0.999            # the gap is 3.8 texels wide, borders inside it
    uv = out["uv"]
    centre = (np.abs(uv[..., 0] - 0.5) < 0.1) & (np.abs(uv[..., 1] - 0.5) < 0.1)
    assert edge[centre].max() == 0.0
    assert out["height"][border].max() == 0.0


@pytest.mark.parametrize("name,params", [
    ("tiles", {"row_offset": 0.25}),
    ("tiles", BRICKS),
    ("hex", {}),
])
def test_tiles_tile_exactly(ev, name, params):
    """Height/edge/uv at N with 2x counts == 2 x 2 copies of N/2 (lengths halve with the tile)."""
    d = get_registry().lookup(name)
    base = d.full_params({**params, "height_var": 0.0, "wear": 0.0})
    cx, cy = base["count"]
    cy += cy & 1 if name == "hex" else 0
    big = P.run_node(ev, d, {**base, "count": (2 * cx, 2 * cy), "gap": base["gap"] / 2,
                             "bevel": base["bevel"] / 2}, {}, (N, N))
    small = P.run_node(ev, d, {**base, "count": (cx, cy)}, {}, (N // 2, N // 2))
    for o in ("height", "edge", "uv"):
        tiled = np.tile(small[o], (2, 2) + (1,) * (small[o].ndim - 2))
        assert np.abs(big[o] - tiled).max() <= 1e-4, o


WORN = [("tiles", {"row_offset": 0.5, "corner": 0.02, "size_var": 0.2}), ("tiles", {"column_offset": 0.5}), ("tiles", {k: v for k, v in BRICKS.items() if k != "wear"}), ("hex", {}),
        ("ashlar", {})]


@pytest.mark.parametrize("name,params", WORN)
def test_wear_only_takes_material_away(ev, name, params):
    """Layout, ids and uv stay, every piece loses some of its edge, and no two lose the same."""
    old, new = (render(ev, name, px=512, seed=3, **params, wear=w) for w in (0.0, 1.0))
    for o in ("id", "uv", "parity"):
        assert np.array_equal(old[o], new[o]), o
    deep = old["edge"] > 0.99                                            # the joint stays a joint
    assert new["edge"][deep].min() > 0.93 and new["height"].mean() < old["height"].mean()
    lost = np.array([(new["edge"] - old["edge"])[old["id"] == i].mean() for i in np.unique(old["id"])])
    assert lost.mean() > 0.01 and lost.std() > 0.02 * lost.mean()


@pytest.mark.parametrize("name,params", WORN)
def test_worn_pieces_run_over_the_tile_border(ev, name, params):
    """No step over the border is larger than the largest between two lines inside."""
    h = render(ev, name, px=512, seed=3, **params, wear=1.0)["height"].astype(np.float64)
    for axis in (0, 1):
        step = np.abs(h - np.roll(h, 1, axis)).mean(axis=1 - axis)
        assert step[0] <= step[1:].max(), axis


def test_hex_rounds_rows_up_to_even(ev):
    a = render(ev, "hex", count=(6, 7))
    b = render(ev, "hex", count=(6, 8))
    for o in a:
        assert np.array_equal(a[o], b[o]), o


def test_height_var_is_per_tile(ev):
    out = render(ev, "tiles", count=(4, 4), height_var=0.8, bevel=0.0, gap=0.0)
    h, ids = out["height"], out["id"]
    tops = [h[(ids == v) & (out["edge"] == 0)] for v in np.unique(ids)]
    assert all(t.size and np.ptp(t) == 0.0 for t in tops)       # flat top per tile
    assert len({float(t[0]) for t in tops}) == 16               # different between tiles


# --------------------------------------------------------------------------
# Weave


def test_weave_odd_count_rounds_up(ev):
    a, b = render(ev, "weave", count=7), render(ev, "weave", count=8)
    assert np.array_equal(a["height"], b["height"]) and np.array_equal(a["id"], b["id"])


def test_weave_over_under(ev):
    """At crossings the weft (ids 1..c) and warp (ids c+1..2c) alternate like a checkerboard."""
    c = 8
    ids = render(ev, "weave", count=c, width=0.9)["id"]
    step = N // c
    top = np.array([[ids[(j * step) % N, (i * step) % N] for i in range(c)] for j in range(c)])
    weft = top <= c
    assert np.array_equal(weft, (np.add.outer(np.arange(c), np.arange(c)) % 2) == 0)


# --------------------------------------------------------------------------
# Scatter


def test_rough_weave_has_threads_of_its_own(ev):
    """rough: no two threads alike, still over and under and still seamless; rough 0: all the same."""
    c = 8
    for rough in (0.0, 0.5):
        out = render(ev, "weave", 512, count=c, rough=rough)
        h, ids = out["height"], out["id"]
        width = [float((ids == 1 + c + i).sum()) for i in range(c)]          # texels each thread shows
        spread = np.std(width) / np.mean(width)
        assert (spread < 0.01) if rough == 0 else (spread > 0.03), (rough, spread)
        # the crossing (i, j) shows the weft where i + j is even
        at = [int(k * 512 / c) for k in range(c)]
        top = np.array([[1 <= ids[y, x] <= c for x in at] for y in at])
        want = np.add.outer(np.arange(c), np.arange(c)) % 2 == 0
        assert (top == want).mean() > 0.95, rough
        # the step over the border is no larger than the steps inside
        inner = np.abs(np.diff(h, axis=1)).mean(axis=0)
        assert np.abs(h[:, 0] - h[:, -1]).mean() <= inner.max() * 1.05, rough


def test_scatter_count_and_coverage(ev):
    count, size = 60, 0.015
    out = render(ev, "scatter", count=count, size=size, scale=(1.0, 1.0), profile="flat",
                 softness=0.0, value=(1.0, 1.0))
    ids = out["id"]
    visible = len(np.unique(ids[ids > 0]))
    assert count * 0.85 <= visible <= count
    r = size * N
    expected = 1.0 - math.exp(-count * math.pi * r * r / (N * N))     # Poisson coverage
    cover = float((out["height"] > 0.5).mean())
    assert abs(cover - expected) <= 0.25 * expected


@pytest.mark.parametrize("params", [
    {"count": 40, "size": 0.2, "scale": (0.5, 1.0)},                  # one big bucket
    {"count": 5000, "size": 0.004, "shape": "star", "combine": "add"},  # 64 x 64 buckets
    {"count": 400, "shape": "line", "aspect": 0.05, "profile": "cone"},
])
def test_scatter_buckets_match_brute_force(ev, params):
    d = get_registry().lookup("scatter")
    full = d.full_params(params)
    got = P.run_node(ev, d, full, {}, (N, N))
    ctx = P._ctx((N, N))
    want = SC.scatter(ctx, {}, d.kernel_values(full, ctx))
    assert np.abs(got["height"] - want["height"]).max() <= 1e-4
    assert (got["id"] != want["id"]).mean() <= 1e-3


def test_scatter_add_at_least_max(ev):
    a = render(ev, "scatter", combine="max", count=300)["height"]
    b = render(ev, "scatter", combine="add", count=300)["height"]
    assert (b >= a - 1e-6).all() and b.max() > a.max()


def test_scatter_dense_is_fast_enough(ev):
    """5000 stamps at 512 px must not loop over every stamp per texel."""
    import time
    d = get_registry().lookup("scatter")
    params = d.full_params({"count": 5000, "size": 0.01})
    P.run_node(ev, d, params, {}, (512, 512))
    t = time.perf_counter()
    P.run_node(ev, d, params, {}, (512, 512))
    assert time.perf_counter() - t < 2.0


def test_scatter_evenness_spreads_stamps():
    """evenness > 0 puts one stamp per grid cell: no two stamps share a cell, gaps shrink."""
    from patina.core.registry import Context
    d = get_registry().lookup("scatter")
    ctx = Context(size=(N, N), seed=1, wrap=True)

    def nn(evenness):
        st = SC.scatter_stamps(ctx, d.kernel_values(d.full_params({"count": 100, "evenness": evenness}), ctx))
        x, y = st["x"] / N, st["y"] / N
        dx = (x[:, None] - x[None, :] + 0.5) % 1 - 0.5
        dy = (y[:, None] - y[None, :] + 0.5) % 1 - 0.5
        dd = np.sqrt(dx * dx + dy * dy)
        np.fill_diagonal(dd, 9.0)
        return dd.min(axis=1)

    rnd, even = nn(0.0), nn(0.6)
    assert even.min() > 2.5 * rnd.min()
    assert even.mean() > 1.3 * rnd.mean()
    grid = nn(1.0)
    assert np.allclose(grid, 0.1, atol=1e-5)             # 10 x 10 grid, spacing 0.1


@pytest.mark.parametrize("name,params", [
    ("hex", {"count": (2, 4)}),     # texel centres on hexagon edges and vertices: exact ties
    ("hex", {"count": (5, 5)}),
    ("hex", {"count": (1, 1)}),
    ("hex", {"count": (6, 7)}),     # non-power-of-two counts: negative indices wrap through wrap_coord
    ("tiles", {**BRICKS, "count": (6, 3)}),
    ("tiles", {"count": (3, 5), "row_offset": 0.25}),
    ("planks", {"count": (3, 5)}),
])
@pytest.mark.parametrize("px", [64, 256])
def test_tile_ids_match_reference_on_ties(ev, name, params, px):
    """Ids are exact on every device, also for texels on a tile border (GPU parity, 2026-12)."""
    d = get_registry().lookup(name)
    full = d.full_params(params)
    got = P.run_node(ev, d, full, {}, (px, px))
    ctx = P._ctx((px, px), decl=d)
    want = d.reference_fn()(ctx, {}, d.kernel_values(full, ctx))
    assert np.array_equal(got["id"], want["id"]), int((got["id"] != want["id"]).sum())
    assert np.abs(got["uv"] - want["uv"]).max() <= 1e-5
