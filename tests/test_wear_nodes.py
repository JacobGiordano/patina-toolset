"""Node-specific checks for the wear-pattern nodes:
tile_random on Id fields, scatter v2 (density, value_from, stamp), scratches v2 (bundles,
taper, curve, breakup), smear. The generated property tests cover tiling, ranges and
references; these check what the spec promises about each node's behaviour."""

import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.lang import compile_recipe
from patina.testing import properties as P
from patina.tex.reference import rng as R

N = 128


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def run(ev, name, inputs, size=N, **params):
    d = get_registry().lookup(name)
    if d.polymorphic:
        d = d.specialise({n: ("Id" if a.dtype == np.uint32 else ("Color" if a.ndim == 3 else "Gray"))
                          for n, a in inputs.items()})
    return P.run_node(ev, d, d.full_params(params), inputs, (size, size))


def recipe(ev, text, names, size=N):
    res = compile_recipe(text, "t.pat", registry=get_registry())
    assert res.ok, [str(d) for d in res.diagnostics]
    refs = [res.ir["names"][n] for n in names]
    r = ev.evaluate(res.ir, size=(size, size), outputs=refs)
    return [r.fields[x] for x in refs]


# ---------------------------------------------------------------- tile_random

@pytest.mark.parametrize("src", [
    "tiles(count=(4, 3)).id", "masonry(count=(4, 8)).id", "planks(count=(6, 1)).id",
    "hex(count=(4, 4)).id", "scatter(count=40, size=0.05, profile=\"flat\").id",
])
def test_tile_random_on_ids_is_constant_per_id_and_differs(ev, src):
    ids, val = recipe(ev, f"i = {src}\nv = tile_random(i)\n", ["i", "v"])
    keys = np.unique(ids)
    assert len(keys) >= 4
    per = {}
    for k in keys:
        vs = np.unique(val[ids == k])
        assert len(vs) == 1, f"id {k} has {len(vs)} values"
        per[int(k)] = float(vs[0])
    assert len(set(per.values())) == len(per)       # every id its own value (24-bit draws)


def test_tile_random_id_key_is_the_id(ev):
    ids = np.repeat(np.repeat(np.arange(64, dtype=np.uint32).reshape(8, 8), 16, 0), 16, 1)
    out = run(ev, "tile_random", {"id": ids}, seed=3)["value"]
    s = R.hash_seed(P.DEFAULT_SEED, 3)
    want = R.u01(R.hash3(s, ids, np.uint32(0), np.uint32(0)))
    assert np.array_equal(out, want.astype(np.float32))


def test_tile_random_gray_path_unchanged(ev):
    """Version 2 on a worley id gives the bytes version 1 gave: key = u32(id * 2^24)."""
    w, v = recipe(ev, "w = worley(scale=6).id\nv = tile_random(w, seed=2)\n", ["w", "v"])
    k = (np.clip(w, 0, 1).astype(np.float32) * np.float32(16777216.0)).astype(np.uint32)
    s = R.hash_seed(0, 2)
    assert np.array_equal(v, R.u01(R.hash3(s, k, np.uint32(0), np.uint32(0))).astype(np.float32))


# ---------------------------------------------------------------- scatter v2

def blob(n, sx=0.45, sy=0.2):
    """A smooth elliptical stamp that fades to 0 well inside the image."""
    u = (np.arange(n) + 0.5) / n - 0.5
    X, Y = np.meshgrid(u, u, indexing="xy")
    r2 = (X / sx) ** 2 + (Y / sy) ** 2
    return (np.clip(1 - r2, 0, 1) ** 2).astype(np.float32)


def scatter(ev, px=N, inputs=None, **params):
    d = get_registry().lookup("scatter")
    return P.run_node(ev, d, d.full_params(params), inputs or {}, (px, px))


def test_scatter_density_keeps_a_subset(ev):
    p = dict(count=400, size=0.02, scale=(1.0, 1.0), profile="flat", softness=0.0, value=(1.0, 1.0))
    full = scatter(ev, **p)
    half = scatter(ev, inputs={"density": np.full((N, N), 0.5, np.float32)}, **p)
    ids_full = set(np.unique(full["id"])) - {0}
    ids_half = set(np.unique(half["id"])) - {0}
    # a constant density keeps each candidate with probability 0.5 (binomial: 200 +- 10)
    st = len(ids_half) / max(len(ids_full), 1)
    assert 0.4 < st < 0.6, st
    # kept stamps are a subset, drawn exactly where they were: where a kept stamp wins, it
    # wins with the same value as without density, unless a rejected one covered it there
    assert ids_half <= ids_full
    m = half["id"] > 0
    assert (half["height"][m] <= full["height"][m] + 1e-6).all()
    assert half["height"].sum() < full["height"].sum()


def test_scatter_density_zero_and_one(ev):
    p = dict(count=300, size=0.02)
    none = scatter(ev, inputs={"density": np.zeros((N, N), np.float32)}, **p)
    assert none["height"].max() == 0.0 and none["id"].max() == 0
    alln = scatter(ev, inputs={"density": np.ones((N, N), np.float32)}, **p)
    assert np.array_equal(alln["height"], scatter(ev, **p)["height"])


def test_scatter_value_from_scales_stamps(ev):
    p = dict(count=200, size=0.03, profile="flat", softness=0.0, value=(1.0, 1.0))
    full = scatter(ev, **p)["height"]
    half = scatter(ev, inputs={"value_from": np.full((N, N), 0.5, np.float32)}, **p)["height"]
    assert np.allclose(half, 0.5 * full, atol=1e-6)


def test_scatter_stamp_image_is_drawn(ev):
    """One big unrotated stamp of the blob: the output around its centre is the blob."""
    n = 256
    out = scatter(ev, n, inputs={"stamp": blob(n)}, count=1, size=0.2, scale=(1.0, 1.0),
                  angle=0.0, angle_spread=0.0, value=(1.0, 1.0))["height"]
    assert out.max() > 0.95
    ys, xs = np.nonzero(out > 0.05)
    w = xs.max() - xs.min() if xs.max() - xs.min() < n // 2 else n - (np.ptp((xs + n // 2) % n))
    h = ys.max() - ys.min() if ys.max() - ys.min() < n // 2 else n - (np.ptp((ys + n // 2) % n))
    # the blob spans about 0.9 x 0.4 of the stamp, the stamp is 0.4 tile = 102 texels
    assert 80 < w < 105 and 30 < h < 50, (w, h)


def test_scatter_stamp_grid_uses_cells(ev):
    """stamp_grid=2 on a 2 x 2 image of four different levels: every stamp is one level."""
    q = np.zeros((N, N), np.float32)
    levels = (0.25, 0.5, 0.75, 1.0)
    for k, v in enumerate(levels):
        cy, cx = divmod(k, 2)
        q[cy * N // 2:(cy + 1) * N // 2, cx * N // 2:(cx + 1) * N // 2] = v
    out = scatter(ev, inputs={"stamp": q}, count=60, size=0.03, scale=(1.0, 1.0), angle_spread=0.0,
                  value=(1.0, 1.0), stamp_grid=2)
    ids, h = out["id"], out["height"]
    seen = set()
    for i in np.unique(ids[ids > 0]):
        v = np.unique(np.round(h[ids == i], 4))
        assert len(v) == 1, (i, v)         # flat inside a cell: no bleeding from the neighbours
        seen.add(float(v[0]))
    assert seen == set(levels)


def _seam_outlier(a, axis):
    steps = np.abs(np.roll(a, -1, axis=axis) - a).mean(axis=1 - axis)
    return steps[-1], np.percentile(steps[:-1], 99)


def test_scatter_seam_with_inputs_bound(ev):
    U, V = np.meshgrid((np.arange(N) + 0.5) / N, (np.arange(N) + 0.5) / N, indexing="xy")
    dens = (0.5 + 0.5 * np.sin(2 * np.pi * (2 * U + V))).astype(np.float32)
    out = scatter(ev, inputs={"stamp": blob(N), "density": dens, "value_from": dens},
                  count=3000, size=0.02, scale=(0.6, 1.0))["height"].astype(np.float64)
    for axis in (0, 1):
        seam, p99 = _seam_outlier(out, axis)
        assert seam <= 1.5 * p99 + 1e-6, (axis, seam, p99)


def test_scatter_resolution_with_density_and_stamp(ev):
    """512 vs 2048 box-downsampled, with a smooth density (perlin freq 4) and a smooth stamp."""
    res = {}
    for n in (512, 2048):
        text = ("d = perlin(freq=4, seed=3)\n"
                "s = shape(\"disc\", size=(0.8, 0.8)).blur(0.08)\n"
                "o = scatter(count=3000, size=0.015, scale=(0.6, 1.0), stamp=s, density=d, "
                "value_from=d, stamp_grid=2)\n")
        res[n] = recipe(ev, text, ["o"], n)[0]
    d = np.abs(P.box_down(res[2048], 4) - res[512]).mean()
    scale = np.abs(res[512] - res[512].mean()).mean()
    assert d < 0.1 * scale + 1e-3, (d, scale)


# ---------------------------------------------------------------- scratches v2

def scratches(ev, px=N, inputs=None, **params):
    d = get_registry().lookup("scratches")
    return P.run_node(ev, d, d.full_params(params), inputs or {}, (px, px))["out"]


def test_scratches_defaults_match_version_1_look(ev):
    """Defaults reproduce version 1's look, not its texels: mean and coverage (share above 0.1)
    within 5 % of version 1, over 8 seeds at 512. Version 1 numbers measured on lavapipe from
    main df03dbe: mean 0.00552, coverage 0.01903. (Share above 0 differs more: version 1 had a
    one-texel anti-aliasing fringe; version 2's hairline thins to nothing at its ends.)"""
    ms, cs = [], []
    for seed in range(8):
        o = scratches(ev, 512, seed=seed)
        ms.append(o.mean())
        cs.append((o > 0.1).mean())
    assert abs(np.mean(ms) / 0.00552 - 1) < 0.05, np.mean(ms)
    assert abs(np.mean(cs) / 0.01903 - 1) < 0.05, np.mean(cs)


def _components(mask):
    """Number of 4-connected wrapped regions of a boolean mask."""
    h, w = mask.shape
    lab = np.where(mask, np.arange(h * w).reshape(h, w), -1)
    big = h * w + 1
    while True:
        cur = np.where(mask, lab, big)
        new = cur.copy()
        for sh, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            new = np.minimum(new, np.where(mask, np.roll(cur, sh, axis=ax), big))
        new = np.where(mask, new, -1)
        if np.array_equal(new, lab):
            break
        lab = new
    return len(np.unique(lab[mask]))


def _dilate(m, r):
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(m, (dy, dx), axis=(0, 1))
    return out


def test_scratches_bundles_form_count_groups(ev):
    """bundle_size=20 gives `count` stroke groups: closing the gaps between a bundle's
    hairlines (dilate by the bundle width) leaves one region per stroke."""
    n, count = 256, 6
    p = dict(count=count, bundle_size=20, bundle_width=0.02, length=(0.06, 0.08), fan=3.0,
             width=0.002, angle_spread=360.0, depth=(1.0, 1.0))
    for seed in (1, 2, 3):
        o = scratches(ev, n, seed=seed, **p)
        g = _components(_dilate(o > 0.02, 4))
        single = _components(_dilate(scratches(ev, n, seed=seed, **{**p, "bundle_size": 1}) > 0.02, 4))
        assert count - 2 <= g <= count, (seed, g)
        assert g <= single + 1


def test_scratches_density(ev):
    p = dict(count=200, bundle_size=3)
    assert scratches(ev, inputs={"density": np.zeros((N, N), np.float32)}, **p).max() == 0.0
    assert np.array_equal(scratches(ev, inputs={"density": np.ones((N, N), np.float32)}, **p),
                          scratches(ev, **p))
    half = scratches(ev, inputs={"density": np.full((N, N), 0.5, np.float32)}, **p)
    full = scratches(ev, **p)
    assert (half <= full + 1e-6).all() and 0.3 < half.mean() / full.mean() < 0.7


def test_scratches_taper_is_one_sided(ev):
    """taper=1: a horizontal hairline is strong at its start (-x end) and fades to its end."""
    n = 256
    o = scratches(ev, n, count=1, length=(0.4, 0.4), width=0.01, angle=0.0, angle_spread=0.0,
                  depth=(1.0, 1.0), taper=1.0, seed=4)
    cols = o.max(axis=0)
    xs = np.nonzero(cols > 0.02)[0]
    # unwrap the run of columns (it may cross the border)
    order = np.roll(np.arange(n), -int(np.argmin(cols > 0.02)))
    run = [x for x in order if cols[x] > 0.02]
    first, last = cols[run[: len(run) // 4]].mean(), cols[run[-len(run) // 4:]].mean()
    assert len(xs) > 0.3 * n and first > 3 * last, (first, last)


def test_scratches_curve_and_breakup(ev):
    n = 256
    base = dict(count=1, length=(0.4, 0.4), width=0.004, angle=0.0, angle_spread=0.0,
                depth=(1.0, 1.0), seed=5)
    straight = scratches(ev, n, **base)
    bent = scratches(ev, n, curve=1.0, **base)
    rows = lambda o: np.count_nonzero(o.max(axis=1) > 0.05)  # noqa: E731
    assert rows(bent) > 3 * rows(straight)
    broken = scratches(ev, n, breakup=1.0, **base)
    assert broken.sum() < 0.85 * straight.sum() and (broken <= straight + 1e-6).all()


def test_scratches_rough_is_no_ruled_stroke(ev):
    """One wide gouge: rough 0 is the same V section all along, mirrored about its centre line; rough leans it,
    presses here and there and tears its sides, without making it weaker on average."""
    n = 512
    base = dict(count=1, length=(0.45, 0.45), width=0.04, angle=0.0, angle_spread=0.0, depth=(1.0, 1.0))
    lop, strength = {}, {}
    for rough in (0.0, 0.5):
        per_seed, means = [], []
        for seed in range(6):
            o = scratches(ev, n, rough=rough, seed=seed, **base)
            o = np.roll(o, n // 2 - int(np.argmax(o.max(axis=0))), axis=1)[:, n // 2 - 40: n // 2 + 40]
            o = np.roll(o, n // 2 - int(np.argmax(o.sum(axis=1))), axis=0)
            top, low = o[: n // 2].sum(axis=0), o[n // 2 + 1:].sum(axis=0)
            per_seed.append(np.abs(top - low).mean() / o.sum(axis=0).mean())
            means.append(o.mean())
        lop[rough], strength[rough] = np.mean(per_seed), np.mean(means)
    assert lop[0.0] < 0.08 and lop[0.5] > 2 * lop[0.0], lop
    assert 0.75 < strength[0.5] / strength[0.0] < 1.25, strength


def test_scratches_seam_with_density(ev):
    U, V = np.meshgrid((np.arange(N) + 0.5) / N, (np.arange(N) + 0.5) / N, indexing="xy")
    dens = (0.5 + 0.5 * np.sin(2 * np.pi * (U + 2 * V))).astype(np.float32)
    out = scratches(ev, inputs={"density": dens}, count=1500, bundle_size=4, curve=0.5,
                    breakup=0.5, width_var=0.5).astype(np.float64)
    for axis in (0, 1):
        seam, p99 = _seam_outlier(out, axis)
        assert seam <= 1.5 * p99 + 1e-6, (axis, seam, p99)


def test_scratches_too_many_hairlines_is_e205(ev):
    from patina.core.evaluator import EvaluationError
    with pytest.raises(EvaluationError) as e:
        scratches(ev, count=5000, bundle_size=9)
    assert e.value.diagnostics[0]["code"] == "E205"


# ---------------------------------------------------------------- smear

def disc(n, cx, cy, r):
    U, V = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing="xy")
    return ((U - cx) ** 2 + (V - cy) ** 2 < r * r).astype(np.float32)


def test_smear_disc_keeps_left_edge_and_grows_right(ev):
    n, L = 256, 0.1
    x = disc(n, 80, 128, 12)
    out = run(ev, "smear", {"x": x}, n, angle=0.0, length=L, falloff=0.0, mode="max")["out"]
    cols = np.nonzero(out[128] > 0.5)[0]
    src = np.nonzero(x[128] > 0.5)[0]
    assert abs(int(cols.min()) - int(src.min())) <= 1
    assert abs(int(cols.max()) - (int(src.max()) + L * n)) <= 1
    assert np.array_equal(out[x > 0.5], x[x > 0.5])           # the mark itself is untouched


def test_smear_falloff_zero_is_one_sided_dilation(ev):
    n, L = 128, 0.0625                     # 8 texels: 8 steps of exactly one texel
    rng = np.random.default_rng(3)
    x = (rng.random((n, n)) > 0.995).astype(np.float32)
    out = run(ev, "smear", {"x": x}, n, angle=0.0, length=L, falloff=0.0, mode="max")["out"]
    k = int(round(L * n))
    want = x.copy()
    for i in range(1, k + 1):
        want = np.maximum(want, np.roll(x, i, axis=1))       # out(p) = max x(p - i)
    assert np.array_equal(out, want)


def test_smear_tail_fades_and_points_down_at_90(ev):
    n = 256
    x = disc(n, 128, 60, 6)
    out = run(ev, "smear", {"x": x}, n, angle=90.0, length=0.2, falloff=1.0, mode="max")["out"]
    col = out[:, 128]
    assert col[80] > col[100] > col[110] > 0  # fading downwards
    assert col[40] == 0.0                                            # nothing upstream


def test_smear_length_by_scales_at_destination(ev):
    n = 128
    x = disc(n, 30, 64, 5)
    lb = np.zeros((n, n), np.float32)
    lb[:, 60:] = 1.0                       # tails only land where length_by is 1
    out = run(ev, "smear", {"x": x, "length_by": lb}, n, angle=0.0, length=0.4, falloff=0.0,
              length_at="tail")["out"]
    assert out[64, 40:60].max() == 0.0 and out[64, 60:75].min() > 0.5
