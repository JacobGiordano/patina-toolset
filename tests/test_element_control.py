"""Per-element control: pick cells of a grid (grid.pick / grid.cell / pick_cells), points
repeated per cell, vertical planks, ashlar courses, colonies(feather=), fract / mod / sin."""

from __future__ import annotations

import numpy as np
import pytest

from patina.core.evaluator import Evaluator, evaluate
from patina.core.registry import get_registry
from patina.lang import compile_recipe
from patina.testing import properties as P
from patina.tex.reference.planks import planks as planks_ref

N = 128


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


@pytest.fixture(autouse=True)
def _device(monkeypatch, gpu_spec):
    monkeypatch.setenv("PATINA_DEVICE", gpu_spec)


def run(ev, name, n=N, inputs=None, **params):
    d = get_registry().lookup(name)
    return P.run_node(ev, d, d.full_params(params), inputs or {}, (n, n))


def named(src, names, n=N):
    r = compile_recipe(src)
    assert r.ok, [str(d) for d in r.diagnostics]
    refs = [r.ir["names"][k] for k in names]
    res = evaluate(r.ir, size=(n, n), outputs=refs)
    return [res.fields[k] for k in refs]


def codes(src):
    return [d.code for d in compile_recipe(src).diagnostics]


# --------------------------------------------------------------------------- pick cells

GRID = 'g = tiles(count=(4, 8), row_offset=0.5, gap=0.01, bevel=0.008, height_var=0.15, wear=0.4, align="edge", seed=2)\n'
END = 'material(base=surface(albedo="#808080", height=g.height))\n'


def test_cell_is_the_cell_at_column_row(ev):
    """grid.cell(c, r) covers exactly the texels whose id is 1 + r * columns + c."""
    one, ids = named(GRID + "m = g.cell(1, 2)\ni = g.id\n" + END, ["m", "i"])
    assert np.array_equal(one > 0.5, ids == 1 + 2 * 4 + 1)
    # row 2 sits in the third eighth of the image (align="edge": rows from the top edge)
    ys = np.nonzero(one.max(axis=1) > 0.5)[0]
    assert ys.min() == 2 * N // 8 and ys.max() == 3 * N // 8 - 1


def test_pick_count_picks_that_many_cells_and_follows_the_seed(ev):
    a, b, ids = named(GRID + "a = g.pick(count=3, seed=1)\nb = g.pick(count=3, seed=2)\ni = g.id\n" + END,
                      ["a", "b", "i"])
    for m in (a, b):
        assert len(np.unique(ids[m > 0.5])) == 3
    assert not np.array_equal(a, b)


def test_pick_lists_and_count_add_up(ev):
    m, ids = named(GRID + "m = g.pick(cells=[(0, 0), (3, 7)], count=2, seed=5)\ni = g.id\n" + END, ["m", "i"])
    got = set(np.unique(ids[m > 0.5]).tolist())
    assert {1, 1 + 7 * 4 + 3} <= got and len(got) == 4


def test_pick_on_vertical_planks_and_tiles_with_column_offset(ev):
    src = ('g = planks(count=(6, 1), direction="y", length_var=0)\nm = g.cell(2, 0)\ni = g.id\n'
           'material(base=surface(albedo="#808080", height=g.height))\n')
    m, ids = named(src, ["m", "i"])
    assert np.array_equal(m > 0.5, ids == 3)
    src = ('g = tiles(count=(4, 4), column_offset=0.5)\nm = g.cell(1, 3)\ni = g.id\n'
           'material(base=surface(albedo="#808080", height=g.height))\n')
    m, ids = named(src, ["m", "i"])
    assert np.array_equal(m > 0.5, ids == 1 + 3 * 4 + 1)


@pytest.mark.parametrize("line,code", [
    ("m = g.cell(4, 0)", "E205"),            # column past the grid
    ("m = g.pick(cells=[(0, 8)])", "E205"),  # row past the grid
    ("m = g.cell(1.5, 0)", "E206"),
    ("m = g.pick(colour=3)", "E202"),
    ("m = g.pick(3)", "E213"),
    ("m = g.height.cell(1, 1)", "E201"),     # not a grid
])
def test_pick_errors(line, code):
    assert code in codes(GRID + line + "\n" + END.replace("g.height", "g.height + m"))


def test_pick_cells_node_matches_reference(ev):
    from patina.tex.reference.pick_cells import pick_cells as ref

    ids = (1 + np.arange(N)[:, None] // 16 * 8 + np.arange(N)[None, :] // 16).astype(np.uint32)
    p = dict(columns=8, rows=8, cells=((1, 1), (7, 0)), count=5, seed=3)
    out = run(ev, "pick_cells", inputs={"id": ids}, **p)["mask"]
    d = get_registry().lookup("pick_cells")
    ctx = P._ctx((N, N), decl=d)
    want = ref(ctx, {"id": ids}, d.full_params(p))["mask"]
    assert np.array_equal(out, want)
    assert len(np.unique(ids[out > 0.5])) == 7


# --------------------------------------------------------------------------- points(repeat=)

def test_points_repeat_puts_the_list_in_every_cell(ev):
    out = run(ev, "points", positions=((0.5, 0.25),), repeat=(4, 2), size=0.02, profile="flat")
    ids = out["id"]
    assert len(np.unique(ids[ids > 0])) == 8
    # mark (column 1, row 1) at ((1 + 0.5) / 4, (1 + 0.25) / 2) of the tile
    ys, xs = np.nonzero(ids == 1 + 1 * 4 + 1)
    assert abs(xs.mean() + 0.5 - 1.5 / 4 * N) < 1.0 and abs(ys.mean() + 0.5 - 1.25 / 2 * N) < 1.0


def test_points_repeat_one_is_unchanged(ev):
    a = run(ev, "points", positions=((0.2, 0.3), (0.7, 0.6)), size=0.03, seed=4)
    b = run(ev, "points", positions=((0.2, 0.3), (0.7, 0.6)), size=0.03, seed=4, repeat=(1, 1))
    for k in a:
        assert np.array_equal(a[k], b[k]), k


# --------------------------------------------------------------------------- planks(direction="y")

def test_vertical_planks_are_the_transposed_layout(ev):
    x = run(ev, "planks", count=(8, 5), seed=3)
    y = run(ev, "planks", count=(5, 8), seed=3, direction="y")
    assert np.allclose(y["height"], x["height"].T, atol=1e-5)
    assert np.allclose(y["uv"][..., 1], x["uv"][..., 0].T, atol=1e-5)    # uv.y runs along the board
    d = get_registry().lookup("planks")
    full = d.full_params(dict(count=(5, 8), seed=3, direction="y"))
    ctx = P._ctx((N, N), decl=d)
    ref = planks_ref(ctx, {}, {p.name: p.kernel_value(full[p.name], ctx) for p in d.params})
    assert np.array_equal(y["id"], ref["id"])
    # columns of boards: ids 1 + board * count[0] + column
    assert set(np.unique(y["id"]).tolist()) == set(range(1, 41))


def test_planks_default_direction_unchanged(ev):
    a = run(ev, "planks", count=(3, 6), seed=1)
    b = run(ev, "planks", count=(3, 6), seed=1, direction="x")
    for k in a:
        assert np.array_equal(a[k], b[k]), k


# --------------------------------------------------------------------------- ashlar

def test_ashlar_courses_differ_and_wrap(ev):
    out = run(ev, "ashlar", n=256, count=(4, 6), course_var=0.6, seed=2)
    ids = out["id"]
    rows = (ids[:, 0].astype(np.int64) - 1) // 4
    heights = np.bincount(rows, minlength=6)
    assert heights.min() < 0.8 * heights.max()            # courses of different heights
    assert heights.sum() == 256 and rows[0] == 0 and rows[-1] == 5
    h = out["height"]
    # the tile wraps: the step across the borders is like the steps inside (joints run on the top edge)
    inner = np.abs(np.diff(h, axis=1)).max()
    assert np.abs(h[:, 0] - h[:, -1]).max() <= inner + 1e-6
    assert np.abs(h[0, :] - h[-1, :]).max() <= np.abs(np.diff(h, axis=0)).max() + 1e-6


def test_ashlar_without_variation_has_equal_courses(ev):
    out = run(ev, "ashlar", n=128, count=(4, 8), course_var=0.0, length_var=0.0)
    rows = (out["id"][:, 3].astype(np.int64) - 1) // 4
    assert np.all(np.bincount(rows) == 16)


# --------------------------------------------------------------------------- colonies(feather=)

def test_feather_zero_is_unchanged_and_feather_softens(ev):
    p = dict(size=0.15, levels=1, amount=0.5, grain=0.03, seed=3)
    a = run(ev, "colonies", **p)
    b = run(ev, "colonies", feather=0.0, **p)
    for k in a:
        assert np.array_equal(a[k], b[k]), k
    c = run(ev, "colonies", feather=0.6, **p)
    hard = a["mask"]
    soft = c["mask"]
    assert np.all(soft <= hard + 1e-6)                    # only inside the outline
    part = lambda m: ((m > 0.05) & (m < 0.95)).mean()     # noqa: E731
    assert part(soft) > 2 * part(hard)                    # a wide partial margin
    assert soft.mean() < 0.9 * hard.mean()
    for k in ("rim", "height", "interior", "id"):
        assert np.array_equal(a[k], c[k]), k


# --------------------------------------------------------------------------- fract, mod, sin

def test_fract_mod_sin_values(ev):
    x = (np.arange(N * N, dtype=np.float32).reshape(N, N) / np.float32(N * N) * 6 - 3).astype(np.float32)
    f = run(ev, "fract", inputs={"x": x})["out"]
    assert np.allclose(f, x - np.floor(x), atol=1e-6)
    m = run(ev, "mod", inputs={"x": x}, by=0.75)["out"]
    assert m.min() >= 0 and m.max() < 0.75 + 1e-6
    assert np.allclose(m, np.mod(x, 0.75), atol=1e-5)
    s = run(ev, "sin", inputs={"x": x})["out"]
    assert np.allclose(s, np.sin(x), atol=1e-5)


def test_math_concepts_hint():
    r = compile_recipe('x = fbm(freq=2)\ny = arccos(x)\nmaterial(base=surface(albedo=mix("#000000", "#ffffff", y)))\n')
    d = [d for d in r.diagnostics if d.code == "E201"][0]
    assert "arccos" in d.message
    assert compile_recipe('x = fbm(freq=2)\ny = cos(x)\n').ok
