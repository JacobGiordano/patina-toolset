"""scatter(shape="tuft"): grass tufts of thin, slightly curved blades."""

import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P
from patina.tex.reference import scatter as SC
from patina.tex.reference.points import points as points_ref


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def run(ev, name, n, **params):
    d = get_registry().lookup(name)
    return P.run_node(ev, d, d.full_params(params), {}, (n, n))


def ref(name, n, fn, **params):
    d = get_registry().lookup(name)
    full = d.full_params(params)
    ctx = P._ctx((n, n), decl=d)
    kp = {p.name: p.kernel_value(full[p.name], ctx) for p in d.params}
    return fn(ctx, {}, kp)


CASES = [dict(shape="tuft", count=60, size=0.06, aspect=0.05, seed=1),
         dict(shape="tuft", count=200, size=0.03, aspect=0.08, profile="cone", angle_spread=40, seed=2),
         dict(shape="tuft", count=30, size=0.1, aspect=0.03, softness=0.4, combine="add", seed=3)]


@pytest.mark.parametrize("case", CASES)
def test_tuft_matches_reference(ev, case):
    out = run(ev, "scatter", 128, **case)
    r = ref("scatter", 128, SC.scatter, **case)
    for k in ("height", "uv"):
        assert np.abs(out[k] - r[k]).max() < 1e-3, k
    assert (out["id"] == r["id"]).mean() > 0.998


def test_points_draw_tufts(ev):
    case = dict(positions=((0.3, 0.3), (0.7, 0.6)), shape="tuft", size=0.15, aspect=0.05, seed=4)
    out = run(ev, "points", 128, **case)
    r = ref("points", 128, points_ref, **case)
    assert np.abs(out["height"] - r["height"]).max() < 1e-3
    assert out["height"].max() > 0.9


def test_tuft_is_thin_blades_not_a_blob(ev):
    """One big tuft: it covers a small part of its disc, has several separate blades around the
    centre, and reaches out to about its size (7 to 13 blades, the shorter ones stop early)."""
    n = 256
    out = run(ev, "points", n, positions=((0.5, 0.5),), shape="tuft", size=0.2, aspect=0.05,
              profile="flat", seed=5)["height"]
    yy, xx = np.mgrid[0:n, 0:n] + 0.5
    r = np.hypot(xx - n / 2, yy - n / 2)
    hl = 0.2 * n
    disc = r < hl
    on = out > 0.5
    assert 0.03 < on[disc].mean() < 0.3
    assert not on[r > 1.1 * hl].any()
    # blades cross a ring at 40 % of the size as separate runs
    ang = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    ring = out[(n / 2 + 0.4 * hl * np.sin(ang)).astype(int), (n / 2 + 0.4 * hl * np.cos(ang)).astype(int)] > 0.5
    runs = int(np.sum(ring & ~np.roll(ring, 1)))
    assert 5 <= runs <= 13


def test_tuft_resolution_stable(ev):
    case = dict(shape="tuft", count=150, size=0.04, aspect=0.06, seed=6)
    a = run(ev, "scatter", 512, **case)["height"]
    b = run(ev, "scatter", 2048, **case)["height"]
    b = b.reshape(512, 4, 512, 4).mean(axis=(1, 3))
    assert abs(a.mean() - b.mean()) < 0.01
