"""fractures: behaviour the generated property tests cannot see: the mask confines
the cracks, a lines fracture crosses the whole tile, branches add secondary cracks, dist is 0 on
the cracks, and thin cracks keep their average across sizes."""

import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def run(ev, n=128, inputs=None, **params):
    d = get_registry().lookup("fractures")
    return P.run_node(ev, d, d.full_params(params), inputs or {}, (n, n))


def test_rough_breaks_the_walls(ev):
    """rough: the two walls differ and the edge goes on below the size of wiggle; the average stays."""
    p = dict(scale=3, width=0.03, branches=0.0, width_var=0.0)
    old, new, most = (run(ev, 512, rough=r, **p) for r in (0.0, 0.5, 1.0))

    def edge(o):                                       # length of the crack's outline
        on = o["depth"] > 0.3
        return int((on != np.roll(on, 1, 0)).sum() + (on != np.roll(on, 1, 1)).sum())

    assert edge(new) > 1.1 * edge(old) and edge(most) > 1.4 * edge(old)
    assert abs(new["depth"].mean() / old["depth"].mean() - 1) < 0.05


def test_mask_confines_cracks(ev):
    n = 128
    m = np.zeros((n, n), np.float32)
    m[:, : n // 2] = 1.0
    out = run(ev, n, {"mask": m}, scale=6, width=0.01)
    free = run(ev, n, scale=6, width=0.01)
    assert out["depth"][:, n // 2:].max() == 0.0
    np.testing.assert_array_equal(out["depth"][:, : n // 2], free["depth"][:, : n // 2])
    np.testing.assert_array_equal(out["dist"], free["dist"])


def test_one_horizontal_fracture_crosses_the_tile(ev):
    n = 256
    out = run(ev, n, mode="lines", count=1, angle=0, angle_spread=0, width=0.012, branches=0.0)
    d = out["depth"]
    assert (d.max(axis=0) > 0.1).all()                 # every column is cut, also where a broken crack pinches
    clean = run(ev, n, mode="lines", count=1, angle=0, angle_spread=0, width=0.012, branches=0.0, rough=0.0)["depth"]
    assert (clean.max(axis=0) > 0.5).all()
    rows = (d > 0.5).any(axis=1).sum()
    assert rows < n * 0.4                               # one wandering line, not a band


def test_branches_add_secondary_cracks(ev):
    a = run(ev, 256, scale=4, branches=0.0, width=0.012)["depth"]
    b = run(ev, 256, scale=4, branches=0.9, width=0.012)["depth"]
    assert (b >= a - 1e-6).all()
    assert (b > 0.2).mean() > 1.5 * (a > 0.2).mean()


def test_dist_is_zero_on_cracks_and_grows(ev):
    out = run(ev, 256, scale=5, branches=0.0, width=0.01)
    on = out["depth"] > 0.9
    assert out["dist"][on].max() < 2.0 / 256
    assert out["dist"].max() > 0.03


def test_thin_cracks_keep_their_average_across_sizes(ev):
    means = [float(run(ev, n, scale=5, width=0.002, branches=0.0)["depth"].mean()) for n in (256, 1024)]
    assert abs(means[0] - means[1]) < 0.1 * means[1]


# ---- per-piece values: plate id and uv, crack segment ids, line directions


def test_plate_id_is_one_per_plate(ev):
    n = 256
    out = run(ev, n, scale=6, branches=0.0, width=0.008)
    pid, dist = out["id"], out["dist"]
    assert 25 <= len(np.unique(pid)) <= 36 and pid.min() >= 1
    # the id only changes across a crack: neighbours with different ids sit on the crack line
    for ax in (0, 1):
        change = pid != np.roll(pid, 1, axis=ax)
        assert dist[change].max() < 2.2 / n


def test_plate_uv_is_smooth_inside_a_plate(ev):
    n = 256
    out = run(ev, n, scale=5, branches=0.0)
    uv, pid = out["uv"], out["id"]
    same = pid == np.roll(pid, 1, axis=1)
    step = np.abs(uv[..., 0] - np.roll(uv[..., 0], 1, axis=1))
    assert step[same].max() < 0.2                     # continuous inside a plate (warp only)
    assert np.abs(uv).max() < 1.5 and uv[..., 0].std() > 0.2


def test_crack_id_picks_segments(ev):
    n = 256
    out = run(ev, n, scale=5, branches=0.0, width=0.01)
    on = out["depth"] > 0.5
    ids = np.unique(out["crack_id"][on])
    assert 40 <= len(ids) <= 120                      # about 3 edges per plate, 25 plates
    # a crack is one id along its length: neighbouring crack texels mostly share it
    cid = out["crack_id"]
    both = on & np.roll(on, 1, axis=0)
    assert (cid[both] == np.roll(cid, 1, axis=0)[both]).mean() > 0.9
    # secondary cracks get ids of their own
    sec = run(ev, n, scale=5, branches=1.0, width=0.01)["crack_id"]
    assert sec.max() > (1 << 21)


def test_line_pieces_along_a_fracture(ev):
    n = 256
    out = run(ev, n, mode="lines", count=1, angle=0, angle_spread=0, branches=0.0, width=0.012)
    on = out["depth"] > 0.5
    assert len(np.unique(out["crack_id"][on])) == 4   # a horizontal fracture in four pieces
    assert (out["id"] == 1).all() and np.abs(out["uv"]).max() == 0.0


def test_strands_snap_the_angle(ev):
    from types import SimpleNamespace

    from patina.tex.reference.fractures import line_angle, line_table, strands_of
    d = get_registry().lookup("fractures")
    ctx = SimpleNamespace(seed=0)
    for strands, want in ((3, 26.6), (2, 45.0), (1, 0.0)):
        p = d.full_params({"mode": "lines", "count": 3, "angle": 27.0, "angle_spread": 0.0,
                           "strands": strands})
        for r in line_table(ctx, p):
            k = (int(r[0]), int(r[1]))
            assert abs(line_angle(k) - want) < 0.1 and strands_of(k) <= strands
    # one pass per tile at strands=1: a horizontal fracture cuts each column once
    out = run(ev, 256, mode="lines", count=1, angle=27, angle_spread=0, strands=1,
              branches=0.0, width=0.012)
    assert ((out["depth"] > 0.5).any(axis=1).sum()) < 256 * 0.4


def test_stats_note_names_each_line_direction(tmp_path):
    from patina.cli import load
    from patina.core.explain import fracture_lines
    f = tmp_path / "r.pat"
    f.write_text('c = fractures(mode="lines", count=2, angle=27, angle_spread=0)\n'
                 'material(base=surface(albedo="#555555", height=1 - c))\n')
    doc, _, _ = load(str(f))
    ref = next(n["id"] for n in doc["nodes"] if n["type"] == "fractures")
    notes = fracture_lines(doc, ref + ".depth")
    assert len(notes) == 1 and "26.6 degrees (3 passes per tile)" in notes[0] and "strands=1" in notes[0]


@pytest.mark.parametrize("mode", ["lines", "network"])
def test_crack_id_flips_are_near_ties(ev, mode):
    """id and crack_id may differ from numpy only where two cracks (or cells) are equally near: the
    distance to the nearest crack then agrees, whichever was picked (TestSpec.reference_id_share)."""
    from patina.tex.reference import fractures as FR

    decl = P.concrete(get_registry().lookup("fractures"))
    rng = np.random.default_rng(23)
    flips = 0
    for _ in range(12):
        params = P.fuzz_params(decl, rng)
        params["mode"] = mode
        params = decl.full_params(params)
        got = P.run_node(ev, decl, params, {}, (128, 128))
        ctx = P._ctx((128, 128), decl=decl)
        want = FR.fractures(ctx, {}, decl.kernel_values(params, ctx))
        for o in ("id", "crack_id"):
            bad = got[o] != want[o]
            flips += int(bad.sum())
            assert bad.mean() <= decl.tests.reference_id_share, (o, params)
            if bad.any():
                gap = np.abs(got["dist"][bad].astype(np.float64) - want["dist"][bad])
                assert gap.max() < 1e-4, (o, params, gap.max())
    assert flips <= 12
