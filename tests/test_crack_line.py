"""crack_line: one crack between two points, or one in each of a chosen number of grid cells, and
fractures(mask=...) gave an unpredictable number of cracked tiles). Behaviour the generated
property tests cannot see: the end points, the exact count of cracked cells, cracks cut at their
cell border and lined up with tiles(), wrapping in a tile and not down a strip, along."""

from __future__ import annotations

import numpy as np
import pytest

from patina.core.diagnostics import format_text
from patina.core.evaluator import Evaluator
from patina.core.registry import Context, get_registry
from patina.lang.interp import compile_recipe
from patina.tex.reference import crack_line as R
from patina.testing import properties as P

N = 256


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def run(ev, n=N, **params):
    d = get_registry().lookup("crack_line")
    return P.run_node(ev, d, d.full_params(params), {}, (n, n))


def ref(n=N, strip=False, rseed=P.DEFAULT_SEED, **params):
    d = get_registry().lookup("crack_line")
    ctx = Context(size=(n, n), seed=rseed)
    return R.crack_line(ctx, {}, d.kernel_values(d.full_params(params), ctx), strip=strip)


def close(a, b, tol=2e-3, share=0.002):
    bad = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)) > tol
    return bad.mean() <= share


def at(o, x, y, n=N):
    return o[int(y * n), int(x * n)]


def test_one_crack_from_start_to_end(ev):
    o = run(ev, start=(0.1, 0.2), end=(0.8, 0.7), width=0.01, wiggle=0.0, taper=0.0, width_var=0.0,
            branches=0, jitter=0.0, seed=2)
    r = ref(start=(0.1, 0.2), end=(0.8, 0.7), width=0.01, wiggle=0.0, taper=0.0, width_var=0.0,
            branches=0, jitter=0.0, seed=2)
    for k in ("depth", "dist", "along"):
        assert close(o[k], r[k]), k
    # a straight crack: on the line between the points, nothing far from it
    for t in (0.1, 0.5, 0.9):
        x, y = 0.1 + 0.7 * t, 0.2 + 0.5 * t
        assert at(o["depth"], x, y) > 0.5
        assert abs(at(o["along"], x, y) - t) < 0.03
    assert at(o["depth"], 0.9, 0.2) == 0 and at(o["depth"], 0.05, 0.8) == 0
    # it ends at its points: nothing beyond them along the line
    assert at(o["depth"], 0.1 - 0.07, 0.2 - 0.05) == 0 and at(o["depth"], 0.8 + 0.07, 0.7 + 0.05) == 0
    assert abs(at(o["dist"], 0.9, 0.2) - np.hypot(0.9 - 0.8, 0.0)) < 0.12


def test_taper_narrows_both_ends(ev):
    o = run(ev, start=(0.1, 0.5), end=(0.9, 0.5), width=0.02, wiggle=0.0, taper=1.0, width_var=0.0,
            branches=0, seed=3)["depth"]

    def width(x):
        return int((o[:, int(x * N)] > 0.05).sum())

    assert width(0.13) < width(0.5) and width(0.87) < width(0.5)


@pytest.mark.parametrize("chance, want", [(0.25, 4), (0.5, 8), (0.01, 1), (1.0, 16)])
def test_exact_number_of_cracked_cells(ev, chance, want):
    o = run(ev, count=(4, 4), chance=chance, seed=5)
    ids = np.unique(np.asarray(o["id"]))
    assert len(ids[ids > 0]) == want
    cells = R.chosen_cells(0, 4, 4, chance)
    assert len(cells) == want


def test_cracks_stay_in_their_cell_and_line_up_with_tiles(ev):
    for align in ("center", "edge"):
        code = (f't = tiles(count=(4, 4), align="{align}", gap=0, bevel=0)\n'
                f'c = crack_line(start=(-0.3, 0.5), end=(1.3, 0.5), count=(4, 4), chance=0.5, align="{align}", '
                'width=0.01, seed=1)\n'
                'tid = t.id\ncid = c.id\ndep = c.depth\n'
                'material(base=surface(albedo="#808080", height=dep))\n')
        r = compile_recipe(code)
        assert r.ok, format_text(r.diagnostics)
        res = ev.evaluate(r.ir, size=(N, N), outputs=["tid", "cid", "dep"])
        tid = np.asarray(res.fields["tid"]).astype(np.int64)
        cid = np.asarray(res.fields["cid"]).astype(np.int64)
        dep = np.asarray(res.fields["dep"])
        # each crack cell is exactly one tile: the crack ids are constant on every tile
        for v in np.unique(tid):
            assert len(np.unique(cid[tid == v])) == 1
        # the crack runs past its cell (start/end outside 0..1) but is cut at the border
        assert (dep[cid == 0] == 0).all()
        assert (dep[cid > 0] > 0.5).any()


def test_one_crack_wraps_in_a_tile_and_not_down_a_strip(ev):
    code = ('c = crack_line(start=(0.3, 0.7), end=(0.6, 1.3), width=0.01, wiggle=0.0, branches=0, '
            'taper=0.0, seed=4)\ndep = c.depth\n')

    def field(tile):
        mat = f', tile="{tile}"' if tile else ""
        r = compile_recipe(code + f'material(base=surface(albedo="#808080", height=dep){mat})\n')
        assert r.ok, format_text(r.diagnostics)
        return np.asarray(ev.evaluate(r.ir, size=(N, N), outputs=["dep"]).fields["dep"])

    tiled, strip = field(None), field("x")
    assert tiled[: int(0.2 * N)].max() > 0.5          # the part below the tile shows at the top
    assert strip[: int(0.2 * N)].max() == 0           # a strip does not wrap down
    assert close(tiled[int(0.3 * N):], strip[int(0.3 * N):])
    seed = int(compile_recipe('material(base=surface(albedo="#808080"))\n').ir.get("seed", 0))
    p = dict(start=(0.3, 0.7), end=(0.6, 1.3), width=0.01, wiggle=0.0, branches=0, taper=0.0, seed=4)
    assert close(strip, ref(strip=True, rseed=seed, **p)["depth"])
    assert close(tiled, ref(rseed=seed, **p)["depth"])


def test_branches_add_side_cracks(ev):
    p = dict(start=(0.1, 0.5), end=(0.9, 0.5), width=0.01, wiggle=0.0, taper=0.0, jitter=0.0, seed=6)
    none = run(ev, branches=0, **p)["depth"]
    some = run(ev, branches=6, branch_length=0.15, **p)["depth"]
    off = np.abs((np.arange(N) + 0.5) / N - 0.5)[:, None] > 0.03     # rows away from the main line
    assert none[np.broadcast_to(off, none.shape)].max() == 0
    assert some[np.broadcast_to(off, some.shape)].max() > 0.3


def test_jagged_spall_and_sub_branches_match_reference(ev):
    """jagged, spall and sub_branches change the crack geometry/edges and match the numpy reference."""
    base_p = dict(start=(0.1, 0.2), end=(0.9, 0.8), width=0.014, wiggle=0.6, branches=3,
                  branch_length=0.14, seed=9)
    smooth = run(ev, **base_p)["depth"]
    brittle = run(ev, jagged=0.85, spall=0.8, sub_branches=2, **base_p)
    r = ref(jagged=0.85, spall=0.8, sub_branches=2, **base_p)
    assert close(brittle["depth"], r["depth"])
    assert close(brittle["dist"], r["dist"])
    assert np.abs(brittle["depth"] - smooth).max() > 0.25


def test_rough_breaks_the_walls(ev):
    """rough: 0 is the clean groove; broken walls differ from side to side, match the reference and keep the average depth."""
    p = dict(start=(0.1, 0.5), end=(0.9, 0.5), width=0.04, wiggle=0.0, taper=0.0, width_var=0.0, branches=0, jitter=0.0, seed=3)
    clean, broken = run(ev, rough=0.0, **p)["depth"], run(ev, rough=0.5, **p)["depth"]
    assert close(broken, ref(rough=0.5, **p)["depth"])
    cols = slice(int(0.2 * N), int(0.8 * N))

    def walls(d):                                       # rows of the upper and the lower lip in every column
        on = d[:, cols] > 0.15
        return on.argmax(0), N - 1 - on[::-1].argmax(0)

    (cu, cl), (bu, bl) = walls(clean), walls(broken)
    assert cu.std() < 0.1 and cl.std() < 0.1            # straight lips
    assert bu.std() > 0.6 and bl.std() > 0.6            # broken ones (0.8 and 1.0 texels at 256 px)
    assert abs(np.corrcoef(bu, bl)[0, 1]) < 0.9         # not one line drawn twice
    assert abs(broken.mean() / clean.mean() - 1) < 0.25
