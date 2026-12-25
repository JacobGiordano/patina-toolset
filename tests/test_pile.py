"""pile: carpet, towel, fleece, turf, strand by strand."""

import numpy as np
import pytest

from tests.test_wear_kit import border_rank, ev, run  # noqa: F401  (ev is a fixture)


@pytest.mark.parametrize("params", [{}, dict(kind="loop", count=20, twist=0.6), dict(count=13, lean=1.0, clump=1.0, splay=1.0, fibres=40, seed=3)])
def test_it_runs_on_over_the_border(ev, params):  # noqa: F811
    out = run(ev, "pile", **params)
    for name in ("height", "tone", "gap"):
        for axis in (0, 1):
            assert border_rank(out[name], axis) > 0.01, (name, axis)


@pytest.mark.parametrize("kind", ["cut", "loop"])
def test_one_id_per_tuft(ev, kind):  # noqa: F811
    seen = np.unique(run(ev, "pile", kind=kind, count=12, lean=0.0, uneven=0.0, clump=0.0)["id"])
    assert seen.max() <= 144 and len(seen) > 140                                                         # hardly one is hidden when they stand upright; 0 = bare backing


def steps(a, axis):
    return np.abs(np.roll(a, 1, axis) - a).mean()


def test_the_strands_run_the_way_the_tufts_lie(ev):  # noqa: F811
    base = dict(count=8, lean=1.0, stray=0.0, clump=0.0, splay=0.2, twist=0.0, fibres=20)
    right = run(ev, "pile", **base, angle=0)["tone"]
    up = run(ev, "pile", **base, angle=90)["tone"]
    assert steps(right, 0) > 1.3 * steps(right, 1) and steps(up, 1) > 1.3 * steps(up, 0)


def test_a_loop_comes_down_again_and_a_cut_tuft_does_not(ev):  # noqa: F811
    base = dict(count=8, stray=0.0, clump=0.0, uneven=0.0, splay=0.0)
    cut, loop = (run(ev, "pile", kind=k, **base)["height"] for k in ("cut", "loop"))
    assert np.percentile(cut, 10) > np.percentile(loop, 10) + 0.1                                         # the backing shows between loops


def test_clumps_leave_partings(ev):  # noqa: F811
    base = dict(count=40, uneven=0.0, seed=2)
    even, matted = (run(ev, "pile", clump=c, **base)["height"] for c in (0.0, 1.0))

    def broad(h):                                                                                        # differences wider than a few tufts
        n = h.shape[0] // 8
        return h[:n * 8, :n * 8].reshape(8, n, 8, n).mean((1, 3)).std()

    assert broad(matted) > 1.5 * broad(even)


def test_more_fibres_are_finer(ev):  # noqa: F811
    base = dict(count=6, clump=0.0, uneven=0.0, splay=0.3)
    few, many = (run(ev, "pile", fibres=f, **base)["tone"] for f in (3, 48))
    assert steps(many, 0) > 1.3 * steps(few, 0)


def test_finer_than_the_picture_stays_in_range(ev):  # noqa: F811
    out = run(ev, "pile", count=1024)
    assert np.isfinite(out["height"]).all() and 0.4 < out["height"].mean() < 0.9                          # strands are drawn wider, not higher
