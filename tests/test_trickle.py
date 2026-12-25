"""trickle: thin runs out of a source (runs were hard parallel bars with blunt
tops). Behaviour the generated property tests cannot see: every direction and the strip mode
against the reference, runs narrower than their source, taper at both ends, one-way flow,
wrapping in a tile and not in a strip, length_by."""

from __future__ import annotations

import numpy as np
import pytest

from patina.core.diagnostics import format_text
from patina.core.evaluator import Evaluator
from patina.core.registry import Context, get_registry
from patina.lang.interp import compile_recipe
from patina.tex.reference import trickle as R
from patina.testing import properties as P

N = 128


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def run(ev, n=N, inputs=None, **params):
    d = get_registry().lookup("trickle")
    return P.run_node(ev, d, d.full_params(params), inputs or {}, (n, n))


def ref(inputs, n=N, strip=False, rseed=P.DEFAULT_SEED, **params):
    d = get_registry().lookup("trickle")
    ctx = P._ctx((n, n), decl=d)
    ctx = Context(size=ctx.size, seed=rseed)
    return R.trickle(ctx, inputs, d.kernel_values(d.full_params(params), ctx), strip=strip)


def discs(n, centres, r):
    yy, xx = np.mgrid[0:n, 0:n]
    out = np.zeros((n, n), np.float32)
    for cx, cy in centres:
        dx = (xx + 0.5) / n - cx
        dy = (yy + 0.5) / n - cy
        out = np.maximum(out, (np.hypot(dx, dy) < r).astype(np.float32))
    return out


def close(a, b, tol=2e-3, share=0.002):
    bad = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)) > tol
    return bad.mean() <= share


SRC = discs(N, [(0.3, 0.2), (0.7, 0.55), (0.2, 0.8)], 0.04)


@pytest.mark.parametrize("direction", R.DIRECTIONS)
def test_every_direction_matches_the_reference(ev, direction):
    p = dict(direction=direction, length=0.3, spacing=0.01, width=0.012, meander=0.006,
             chance=0.8, seed=3)
    g = run(ev, inputs={"source": SRC}, **p)
    r = ref({"source": SRC}, **p)
    for k in ("out", "halo", "along"):
        assert close(g[k], r[k]), (direction, k, float(np.abs(g[k] - r[k]).max()))
    assert (np.asarray(g["id"]) != r["id"]).mean() <= 0.002


def test_runs_flow_one_way(ev):
    src = discs(N, [(0.5, 0.5)], 0.05)
    p = dict(length=0.3, spacing=0.01, width=0.01, chance=1.0, seed=1)
    down = run(ev, inputs={"source": src}, direction="down", **p)["out"]
    up = run(ev, inputs={"source": src}, direction="up", **p)["out"]
    right = run(ev, inputs={"source": src}, direction="right", **p)["out"]
    assert down[: int(0.44 * N)].max() == 0 and down[int(0.6 * N):].max() > 0.3
    assert up[int(0.56 * N):].max() == 0 and up[: int(0.4 * N)].max() > 0.3
    assert right[:, : int(0.44 * N)].max() == 0 and right[:, int(0.6 * N):].max() > 0.3


def test_runs_are_narrower_than_their_source(ev):
    # one wide source (a fifth of the tile): its runs cover a small share of each row below it
    src = discs(N, [(0.5, 0.2)], 0.1)
    o = run(ev, inputs={"source": src}, length=0.5, spacing=0.03, width=0.008, chance=1.0,
            meander=0.0, seed=2)["out"]
    rows = o[int(0.35 * N): int(0.45 * N)]
    src_w = (src > 0.5).sum(axis=1).max()
    assert ((rows > 0.2).sum(axis=1) < 0.5 * src_w).all()
    # and the runs are separate lines, not one bar: gaps between them inside the source's span
    span = rows[:, int(0.42 * N): int(0.58 * N)]
    assert (span < 0.05).any(axis=1).all()


def test_a_run_tapers_at_both_ends(ev):
    n = 256
    src = np.zeros((n, n), np.float32)
    src[20:24, 96:160] = 1.0              # a ledge two lanes wide; follow one run by its id
    o = run(ev, n, {"source": src}, length=0.6, spacing=0.1, width=0.03, chance=1.0, meander=0.0,
            variation=0.0, taper=0.8, fade_in=0.15, falloff=0.5, seed=5)
    ids = np.asarray(o["id"])
    one = np.bincount(ids[ids > 0]).argmax()
    out = np.where(ids == one, o["out"], 0.0)
    a = np.where(ids == one, o["along"], -1.0)
    rows = [r for r in range(25, n) if out[r].max() > 0]
    assert len(rows) > 0.4 * n

    def row_at(s):   # the row where the run reaches s along its length
        return min(rows, key=lambda r: abs(a[r].max() - s))

    def width(r):
        return int((out[r] > 0.25 * out[r].max()).sum())

    start, mid, tip = row_at(0.01), row_at(0.2), row_at(0.85)
    assert width(start) < width(mid) and width(tip) < width(mid)
    assert out[start].max() < 0.6 * out[mid].max()     # fades in, no blunt top
    assert out[tip].max() < 0.5 * out[mid].max()       # fades out


def test_tiling_runs_wrap_and_strip_runs_do_not(ev):
    src_code = ('pos = tiles(count=(1, 1), gap=0, bevel=0, align="edge").uv.y\n'
                'lip = pos.smoothstep(0.8, 0.82) * (1 - pos.smoothstep(0.84, 0.86))\n'
                'out = trickle(lip, length=0.4, spacing=0.01, width=0.01, chance=1.0, seed=4)\n')

    def field(tile):
        mat = f', tile="{tile}"' if tile else ""
        r = compile_recipe(src_code + f'material(base=surface(albedo="#808080", height=out){mat})\n')
        assert r.ok, format_text(r.diagnostics)
        res = ev.evaluate(r.ir, size=(N, N), outputs=["lip", "out"])
        return np.asarray(res.fields["lip"]), np.asarray(res.fields["out"])

    lip, tiled = field(None)
    _, strip = field("x")
    assert tiled[: int(0.1 * N)].max() > 0.2      # wraps round to the top of the next copy
    assert strip[: int(0.6 * N)].max() == 0       # a strip stops at its bottom edge
    p = dict(length=0.4, spacing=0.01, width=0.01, chance=1.0, seed=4)
    seed = r_seed()
    assert close(strip, ref({"source": lip}, strip=True, rseed=seed, **p)["out"])
    assert close(tiled, ref({"source": lip}, rseed=seed, **p)["out"])


def r_seed():
    return int(compile_recipe('material(base=surface(albedo="#808080"))\n').ir.get("seed", 0))


def test_length_by_shortens_runs(ev):
    src = discs(N, [(0.5, 0.1)], 0.08)
    p = dict(length=0.6, spacing=0.01, width=0.01, chance=1.0, variation=0.0, seed=6)
    full = run(ev, inputs={"source": src}, **p)["out"]
    half = run(ev, inputs={"source": src, "length_by": np.full((N, N), 0.5, np.float32)}, **p)["out"]

    def reach(o):
        return int(np.where(o.max(axis=1) > 0.01)[0].max())

    assert reach(half) < reach(full) - 0.2 * N


def test_seam_across(ev):
    src = np.zeros((N, N), np.float32)
    src[10:14, :] = 1.0            # a full-width ledge: runs everywhere across
    o = run(ev, inputs={"source": src}, length=0.5, spacing=0.008, width=0.012, chance=0.7,
            meander=0.01, seed=7)["halo"].astype(np.float64)
    inner = np.abs(np.diff(o, axis=1)).mean()
    border = np.abs(o[:, 0] - o[:, -1]).mean()
    assert border < 2.5 * inner


# --------------------------------------------------------------------------- start="along"


def seam_and_joint(n):
    """A vertical seam the whole tile tall and one horizontal joint (a bed joint)."""
    yy, xx = np.mgrid[0:n, 0:n]
    seam = np.abs((xx + 0.5) / n - 0.3) < 0.012
    joint = np.abs((yy + 0.5) / n - 0.6) < 0.008
    return seam.astype(np.float32), (seam | joint).astype(np.float32)


@pytest.mark.parametrize("direction", ["down", "right", "up"])
def test_along_matches_the_reference(ev, direction):
    _, src = seam_and_joint(N)
    p = dict(direction=direction, start="along", length=0.2, spacing=0.01, width=0.008, chance=0.5,
             meander=0.004, seed=3)
    g = run(ev, inputs={"source": src}, **p)
    r = ref({"source": src}, **p)
    for k in ("out", "halo", "along"):
        assert close(g[k], r[k]), (direction, k, float(np.abs(g[k] - r[k]).max()))


def test_along_in_a_strip_matches_the_reference(ev):
    _, src = seam_and_joint(N)
    code = ('u = tiles(count=(1, 1), gap=0, bevel=0, align="edge").uv\n'
            'seam = 1 - abs(u.x - 0.3).smoothstep(0.0115, 0.0125)\n'
            'out = trickle(seam, start="along", length=0.3, spacing=0.01, width=0.01, chance=0.7, seed=4)\n'
            'material(base=surface(albedo="#808080", height=out), tile="x")\n')
    r = compile_recipe(code)
    assert r.ok, format_text(r.diagnostics)
    res = ev.evaluate(r.ir, size=(N, N), outputs=["seam", "out"])
    seam = np.asarray(res.fields["seam"])
    want = ref({"source": seam}, strip=True, rseed=r_seed(), start="along", length=0.3, spacing=0.01,
               width=0.01, chance=0.7, seed=4)["out"]
    assert close(np.asarray(res.fields["out"]), want)


def test_a_vertical_seam_sends_runs_only_with_along(ev):
    seam, _ = seam_and_joint(N)
    p = dict(length=0.25, spacing=0.008, width=0.01, chance=0.8, meander=0.0, seed=5)
    edge = run(ev, inputs={"source": seam}, **p)
    along = run(ev, inputs={"source": seam}, start="along", **p)
    # a seam the whole tile tall has no lower edge (lanes that wander out of its side would start runs)
    rows_e = (edge["out"] > 0.2).any(axis=1)
    rows = (along["out"] > 0.2).any(axis=1)
    assert rows.mean() > 0.5 and rows.mean() > 2 * rows_e.mean(), (rows.mean(), rows_e.mean())
    # several runs of their own, not one stripe: the along value restarts at several heights
    starts = (np.asarray(along["id"]) > 0).any(axis=1) & (along["along"].max(axis=1) < 0.1)
    assert starts.sum() >= 3


def test_along_from_a_joint_is_sparse_not_a_comb(ev):
    n = 256
    yy, xx = np.mgrid[0:n, 0:n]
    joints = (np.abs(((yy + 0.5) / n * 4) % 1 - 0.5) > 0.48).astype(np.float32)   # four bed joints
    p = dict(length=0.15, spacing=0.008, width=0.006, chance=0.35, meander=0.002, seed=6)
    comb = run(ev, n, {"source": joints}, rough=0.0, **p)["out"]
    edge = run(ev, n, {"source": joints}, **p)["out"]
    along = run(ev, n, {"source": joints}, start="along", **p)["out"]

    def same(o):                    # share of the runs under the first joint that also hang under the others
        u = [o[int(j * n / 4) + 9] > 0.1 for j in range(4)]
        return np.mean([(u[0] & u[j]).sum() / max(u[0].sum(), 1) for j in (1, 2, 3)])

    # rough=0 from edges: the same lanes carry a run under every joint; along, and edges with rough: different lanes
    assert same(comb) > 0.8 and same(along) < 0.6 and same(edge) < 0.6, (same(comb), same(along), same(edge))
    assert 0.0 < along.mean() < comb.mean()
    assert abs(edge.mean() / comb.mean() - 1) < 0.25        # other lines, not fewer


def test_along_tiles_across_the_top_edge(ev):
    seam, _ = seam_and_joint(N)
    # over several seeds: a run that happens to start or end on the border row makes one step as large as any other
    ratio = []
    for seed in range(8, 16):
        o = run(ev, inputs={"source": seam}, start="along", length=0.4, spacing=0.008, width=0.012,
                chance=0.9, meander=0.006, seed=seed)["halo"].astype(np.float64)
        ratio.append(np.abs(o[0] - o[-1]).mean() / np.abs(np.diff(o, axis=0)).mean())
    assert np.mean(ratio) < 1.8, ratio


def test_start_edge_is_the_default(ev):
    src = discs(N, [(0.5, 0.3)], 0.05)
    p = dict(length=0.3, spacing=0.01, width=0.01, chance=0.8, seed=9)
    a = run(ev, inputs={"source": src}, **p)
    b = run(ev, inputs={"source": src}, start="edge", **p)
    for k in ("out", "halo", "along"):
        assert np.array_equal(a[k], b[k])


# --------------------------------------------------------------------------- rough: no ruled, no copied lines


def test_rough_zero_is_the_drawn_line_and_rough_differs(ev):
    src = discs(N, [(0.3, 0.2), (0.3, 0.7)], 0.06)
    p = dict(length=0.4, spacing=0.02, width=0.02, chance=1.0, variation=0.0, meander=0.0, taper=0.0, fade_in=0.0,
             falloff=0.0, seed=3)
    # one column through a run, two texels beside its middle: even when drawn, uneven when rough
    even, uneven = [], []
    for rough, q in ((0.0, even), (0.6, uneven)):
        o = run(ev, 256, {"source": discs(256, [(0.5, 0.2)], 0.06)}, rough=rough, **p)["out"][int(0.3 * 256): int(0.5 * 256)]
        x = int(o.mean(axis=0).argmax())
        q.append(float(o[:, x + 1].std() / o[:, x + 1].mean()))
    assert even[0] < 0.01 < 0.04 < uneven[0], (even, uneven)
    r = ref({"source": src}, rough=0.8, **p)
    g = run(ev, inputs={"source": src}, rough=0.8, **p)
    for k in ("out", "halo", "along"):
        assert close(g[k], r[k]), k


def test_rough_in_a_strip_matches_the_reference(ev):
    """Ledges down to the very last row: the shader and numpy agree where a strip ends."""
    n = 128
    yy = np.mgrid[0:n, 0:n][0]
    src_code = ('v = tiles(count=(1, 1), gap=0, bevel=0, align="edge").uv.y\n'
                'lip = max(1 - abs(v - 0.2).smoothstep(0.012, 0.014), v.smoothstep(0.97, 0.972))\n'
                'out = trickle(lip, length=0.9, spacing=0.02, width=0.012, chance=0.6, rough=0.7, seed=4)\n'
                'material(base=surface(albedo="#808080", height=out), tile="x")\n')
    r = compile_recipe(src_code)
    assert r.ok, format_text(r.diagnostics)
    res = ev.evaluate(r.ir, size=(n, n), outputs=["lip", "out"])
    want = ref({"source": np.asarray(res.fields["lip"])}, n, strip=True, rseed=r_seed(), length=0.9, spacing=0.02, width=0.012,
               chance=0.6, rough=0.7, seed=4)["out"]
    assert close(np.asarray(res.fields["out"]), want) and want[int(0.3 * n)].max() > 0.2 and yy.shape == want.shape


def test_a_rough_run_ends_softly_at_the_next_edge(ev):
    """Two ledges closer than the runs are long: no run is cut off above the second one, and as many runs leave each ledge."""
    n = 512
    yy = (np.mgrid[0:n, 0:n][0] + 0.5) / n
    src = ((np.abs(yy - 0.2) < 0.006) | (np.abs(yy - 0.4) < 0.006) | (yy < 0.004) | (yy > 0.996)).astype(np.float32)
    o = run(ev, n, {"source": src}, length=0.9, spacing=0.01, width=0.006, chance=0.5, variation=0.0, seed=2)
    a, ids = o["along"], np.asarray(o["id"])
    row = int(0.41 * n)                                    # just below the second ledge: whose runs start here
    for lane in np.unique(ids[row][(a[row] < 0.05) & (ids[row] > 0)]):
        above = np.where(ids[int(0.38 * n)] == lane, a[int(0.38 * n)], np.nan)
        if np.isfinite(above).any():
            assert np.nanmax(above) > 0.75, lane           # what came from the first ledge has nearly run out
    count = [len(np.unique(ids[int(y * n)][(a[int(y * n)] < 0.1) & (ids[int(y * n)] > 0)])) for y in (0.02, 0.22, 0.42)]
    assert max(count) < 1.6 * min(count), count            # the ledge over the tile border is no denser than the others
