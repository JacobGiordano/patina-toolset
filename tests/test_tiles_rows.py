"""tiles, rough-work options: row_jitter, size_var, corner. The generated
property tests fuzz size_var and corner but keep row_jitter 0 (a jittered column border can land
on the image border, which the generic seam heuristic reads as a seam); these check the rest."""

import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P
from patina.tex.reference.tiles import tiles as tiles_ref

N = 256


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def run(ev, name="tiles", n=N, **params):
    d = get_registry().lookup(name)
    return P.run_node(ev, d, d.full_params(params), {}, (n, n))


CASES = [("tiles", dict(count=(6, 8), row_jitter=0.6, seed=3)),
         ("tiles", dict(count=(5, 6), row_jitter=1.0, size_var=0.4, corner=0.02, gap=0.01, align="edge")),
         ("tiles", dict(count=(4, 8), row_offset=0.5, bevel=0.008, wear=0.4, row_jitter=0.3, size_var=0.25, corner=0.01, seed=7)),
         ("tiles", dict(count=(3, 3), corner=0.1, bevel=0.02, gap=0.02))]


@pytest.mark.parametrize("name,case", CASES)
def test_rough_options_match_reference(ev, name, case):
    d = get_registry().lookup(name)
    full = d.full_params(case)
    out = run(ev, name, 128, **case)
    ctx = P._ctx((128, 128), decl=d)
    kp = {p.name: p.kernel_value(full[p.name], ctx) for p in d.params}
    ref = tiles_ref(ctx, {}, kp)
    for k in ("height", "edge", "uv"):
        assert np.abs(out[k] - ref[k]).max() < 1e-4, k
    assert (out["id"] == ref["id"]).mean() > 0.999


def test_defaults_are_the_old_tiles(ev):
    a = run(ev, count=(6, 8), row_offset=0.5, seed=2)
    b = run(ev, count=(6, 8), row_offset=0.5, seed=2, row_jitter=0.0, size_var=0.0, corner=0.0)
    for k in a:
        assert np.array_equal(a[k], b[k]), k


def first_border(ids_row):
    """Index of the first column where the id changes."""
    return int(np.nonzero(ids_row[1:] != ids_row[:-1])[0][0])


@pytest.mark.parametrize("align", ["center", "edge"])
def test_row_jitter_shifts_each_row_and_still_wraps(ev, align):
    cy = 8
    plain = run(ev, count=(4, cy), align=align)["id"]
    rough = run(ev, count=(4, cy), align=align, row_jitter=0.8, seed=5)
    ids, h = rough["id"], rough["height"]
    # middle texel row of each course (center: courses are centred on y = k / cy)
    half = N // (2 * cy) if align == "edge" else 0
    rows = [half + k * N // cy for k in range(cy)]
    starts = [first_border(ids[r]) for r in rows]
    assert len({first_border(plain[r]) for r in rows}) == 1
    assert len(set(starts)) >= cy - 2                     # nearly every row starts elsewhere
    for r in rows:                                        # each course still holds all 4 tiles
        assert len(np.unique(ids[r])) == 4
        # across the left/right border: the same tile or its right-hand neighbour (wraps)
        a, b = int(ids[r, -1]) - 1, int(ids[r, 0]) - 1
        assert b == a or b % 4 == (a + 1) % 4
    # the image border is no rougher than the inside
    step = np.abs(np.diff(h, axis=1)).max(axis=0)
    assert np.abs(h[:, 0] - h[:, -1]).max() <= step.max() + 1e-6


def test_size_var_makes_uneven_joints_inside_the_cell(ev):
    plain = run(ev, count=(4, 4), gap=0.01, bevel=0.0)
    rough = run(ev, count=(4, 4), gap=0.01, bevel=0.0, size_var=0.4, seed=1)
    assert np.array_equal(plain["id"], rough["id"])          # ids and uv cover the whole cell
    assert np.allclose(plain["uv"], rough["uv"])
    face = rough["height"] > 0.5
    ids = rough["id"]
    widths = []
    for t in np.unique(ids):
        m = face & (ids == t)
        cols = np.nonzero(m.any(axis=0))[0]
        rows = np.nonzero(m.any(axis=1))[0]
        assert m.sum() > 0
        widths.append(len(cols))
        assert len(rows) <= N // 4 and len(cols) <= N // 4
    assert face.mean() < (plain["height"] > 0.5).mean() - 0.05
    assert np.std(widths) > 2                                 # faces differ in size


def test_corner_rounds_only_the_corners(ev):
    sq = run(ev, count=(4, 4), gap=0.01, bevel=0.0)["height"]
    rd = run(ev, count=(4, 4), gap=0.01, bevel=0.0, corner=0.05)["height"]
    # cell (1, 1) of the default layout spans x, y in [0.375, 0.625) of the image
    c, m = int(0.375 * N), int(0.5 * N)
    k = 3                                                   # well inside the rounded corner (r = 12.8)
    assert sq[c + k, c + k] > 0.5 and rd[c + k, c + k] < 0.5
    assert sq[m, c + k] == rd[m, c + k]                      # edge middles unchanged
    assert sq[m, m] == rd[m, m]
    assert (rd > 0.5).mean() < (sq > 0.5).mean()


# --------------------------------------------------------------------------- column_offset

@pytest.mark.parametrize("case", [dict(count=(4, 2), column_offset=0.5, gap=0.01),
                                  dict(count=(6, 3), column_offset=0.3, align="edge", height_var=0.5, seed=2),
                                  dict(count=(4, 4), column_offset=-0.5, row_jitter=0.4, corner=0.01, seed=5)])
def test_column_offset_matches_reference(ev, case):
    d = get_registry().lookup("tiles")
    full = d.full_params(case)
    out = run(ev, "tiles", 128, **case)
    ctx = P._ctx((128, 128), decl=d)
    kp = {p.name: p.kernel_value(full[p.name], ctx) for p in d.params}
    ref = tiles_ref(ctx, {}, kp)
    for k in ("height", "edge", "uv", "parity"):
        assert np.abs(np.asarray(out[k], np.float64) - ref[k]).max() < 1e-4, k
    assert (np.asarray(out["id"]) == ref["id"]).all()


def test_column_offset_staggers_columns(ev):
    # count (4, 2), column_offset 0.5: in every column one joint, half a tile height below the
    # neighbouring column's; ids still count across first (1 + row x 4 + column)
    o = run(ev, "tiles", N, count=(4, 2), column_offset=0.5, gap=0.01, bevel=0.0, align="edge")
    edge = np.asarray(o["edge"])
    cols = [int((c + 0.5) * N / 4) for c in range(4)]
    joints = [set(np.where(edge[:, x] > 0.5)[0] // 8) for x in cols]
    assert joints[0] == joints[2] and joints[1] == joints[3] and joints[0] != joints[1]
    ids = np.asarray(o["id"]).astype(int)
    assert ids[2, cols[0]] != ids[2, cols[1]]
    assert sorted(np.unique(ids)) == list(range(1, 9))
    uv = np.asarray(o["uv"])
    assert uv[N // 2, 2, 0] < 0.1          # uv.x still runs across (0 at a column's left side)


def test_row_and_column_offset_together_is_refused(tmp_path, capsys):
    from patina.cli import main

    f = tmp_path / "r.pat"
    f.write_text('t = tiles(count=(4, 4), row_offset=0.5, column_offset=0.5)\n'
                 'material(base=surface(albedo="#808080", height=t.height))\n')
    assert main(["stats", str(f), "--size", "64"]) == 1
    c = capsys.readouterr()
    assert "column_offset" in c.out + c.err


def test_planks_rows_sit_like_tiles_center(ev):
    # the planks doc: row borders at y = (j + 0.5) / count[1], as tiles with the default align
    a = np.asarray(run(ev, "planks", N, count=(2, 8), length_var=0.7, gap=0.01, bevel=0.0)["edge"])
    b = np.asarray(run(ev, "tiles", N, count=(2, 8), gap=0.01, bevel=0.0)["edge"])
    x = 5
    rows_a = set(np.where(a[:, x] > 0.5)[0])
    rows_b = set(np.where(b[:, x] > 0.5)[0])
    assert rows_a == rows_b
    first = [r for r in rows_b if r < N / 8]
    assert abs(np.mean(first) + 0.5 - 0.5 / 8 * N) <= 1      # the first border at y = 0.5 / 8
