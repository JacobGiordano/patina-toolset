"""worley stretch: long cells that still tile. The generated property tests run
worley with stretch 1 only (see the node's TestSpec); these check the stretched path."""

import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P
from patina.tex.reference.worley import stretch_counts, worley as worley_ref


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def run(ev, n, **params):
    d = get_registry().lookup("worley")
    return P.run_node(ev, d, d.full_params(params), {}, (n, n))


CASES = [dict(scale=8, stretch=4, along="y", seed=1),
         dict(scale=12, stretch=3, along="x", jitter=0.6, metric="manhattan", seed=2),
         dict(scale=6, stretch=16, along="y", metric="chebyshev", seed=3),
         dict(scale=5, stretch=2, along="x", seed=4)]


@pytest.mark.parametrize("case", CASES)
def test_stretch_matches_reference(ev, case):
    n = 128
    d = get_registry().lookup("worley")
    full = d.full_params(case)
    out = run(ev, n, **case)
    ctx = P._ctx((n, n), decl=d)
    kp = {p.name: p.kernel_value(full[p.name], ctx) for p in d.params}
    ref = worley_ref(ctx, {}, kp)
    for k in ref:
        assert np.abs(out[k] - ref[k]).max() < 1e-4, k


@pytest.mark.parametrize("case", CASES)
def test_stretch_tiles_and_stays_in_range(ev, case):
    # exact periodicity: the field one tile further along x or y is the same field (the
    # reference at lattice coordinates shifted by the per-axis cell counts)
    from patina.tex.reference import rng
    from patina.tex.reference.value_noise import lattice_offset
    from patina.tex.reference.worley import worley_at, worley_border
    full = get_registry().lookup("worley").full_params(case)
    fx, fy = stretch_counts(full["scale"], full["stretch"], full["along"])
    s = rng.hash_seed(P.DEFAULT_SEED, full["seed"])
    ox, oy = lattice_offset(s)
    t = (np.arange(64, dtype=np.float32) + np.float32(0.5)) / np.float32(64)
    U, V = np.meshgrid(t * np.float32(fx) + ox, t * np.float32(fy) + oy, indexing="xy")
    r = max(fx, fy) / min(fx, fy)
    axy = (1.0, 1.0 / r) if fy < fx else (1.0 / r, 1.0)
    base = worley_at(s, U, V, (fx, fy), full["jitter"], full["metric"])
    for du, dv in ((fx, 0), (0, fy)):
        sh = worley_at(s, U + np.float32(du), V + np.float32(dv), (fx, fy), full["jitter"], full["metric"])
        for a, b in zip(base, sh):
            assert np.abs(a - b).max() < 1e-3
        b0 = worley_border(s, U, V, (fx, fy), full["jitter"], full["metric"], axy)
        b1 = worley_border(s, U + np.float32(du), V + np.float32(dv), (fx, fy), full["jitter"],
                           full["metric"], axy)
        assert np.abs(b0 - b1).max() < 1e-3
    out = run(ev, 256, **case)
    assert out["border"].min() >= 0 and out["border"].max() <= 1
    assert out["f1"].max() <= 1.5 and out["edge"].min() >= 0


def run_lengths(ids, axis):
    a = ids if axis == 1 else ids.T
    return a.size / max(1, int((a != np.roll(a, 1, axis=1)).sum()))


def test_cells_are_longer_along_the_axis(ev):
    assert stretch_counts(8, 4, "y") == (8, 2) and stretch_counts(8, 4, "x") == (2, 8)
    assert stretch_counts(5, 16, "y") == (5, 1)
    ids = run(ev, 512, scale=10, stretch=4, along="y", seed=5)["id"]
    across, along = run_lengths(ids, 1), run_lengths(ids, 0)
    assert 2.5 < along / across < 6.0
    flat = run(ev, 512, scale=10, seed=5)["id"]
    assert 0.7 < run_lengths(flat, 0) / run_lengths(flat, 1) < 1.4


def test_border_gap_is_even_on_every_side(ev):
    # border is a true distance in widths across: the gap border < 0.08 is about as wide on the
    # long sides as on the short ends (lattice distances would make the ends 4x wider)
    n = 512
    out = run(ev, n, scale=8, stretch=4, along="y", jitter=0.0, seed=6)
    gap = out["border"] < 0.08
    cols = gap.mean(axis=0)                  # vertical gaps: whole columns
    rows = gap.mean(axis=1)                  # horizontal gaps: whole rows
    w_vert = (cols > 0.9).sum()
    w_horz = (rows > 0.9).sum()
    assert w_vert > 0 and w_horz > 0
    assert 0.5 < (w_horz / 2) / (w_vert / 8) < 2.0   # 2 horizontal, 8 vertical gaps per tile


def test_stretch_one_is_unchanged(ev):
    a = run(ev, 128, scale=7, seed=9)
    b = run(ev, 128, scale=7, seed=9, stretch=1, along="x")
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


BENT = [dict(scale=6, bend=0.6, seed=1), dict(scale=9, stretch=3, bend=1.0, seed=2)]


@pytest.mark.parametrize("case", BENT)
def test_bend_keeps_the_cells_and_breaks_their_borders(ev, case):
    straight, bent = run(ev, 512, **{**case, "bend": 0.0}), run(ev, 512, **case)
    assert set(np.unique(bent["id"])) == set(np.unique(straight["id"]))      # the same stones
    border = lambda o: ((o["id"] != np.roll(o["id"], 1, 0)) | (o["id"] != np.roll(o["id"], 1, 1))).mean()  # noqa: E731
    assert border(bent) > 1.1 * border(straight)                             # longer: they are crooked
    assert 0.6 < (bent["id"] == straight["id"]).mean() < 0.95


@pytest.mark.parametrize("case", BENT)
def test_bent_cells_run_over_the_tile_border(ev, case):
    o = run(ev, 512, **case)
    for n, a in o.items():
        for axis in (0, 1):
            step = np.abs(a.astype(np.float64) - np.roll(a, 1, axis)).mean(axis=1 - axis)
            assert step[0] <= step[1:].max(), (n, axis)
