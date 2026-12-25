"""colonies, seep, tiles parity, shape ellipse/lozenge and ramp's discrete pick:
behaviour the generated property tests cannot see."""

import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def run(ev, name, n=128, inputs=None, **params):
    d = get_registry().lookup(name)
    return P.run_node(ev, d, d.full_params(params), inputs or {}, (n, n))


def seam_ratio(a):
    a = np.asarray(a, np.float64)
    inner = np.abs(np.diff(a, axis=1)).mean()
    border = np.abs(a[:, 0] - a[:, -1]).mean()
    return border / max(inner, 1e-9)


def seam_rank(a):
    """The step across the border against the 90th percentile of the interior column steps (a
    hard-edged patch field varies a lot from column to column; a seam sits above all of them)."""
    a = np.asarray(a, np.float64)
    cols = np.abs(np.diff(a, axis=1)).mean(axis=0)
    border = np.abs(a[:, 0] - a[:, -1]).mean()
    return border / max(float(np.quantile(cols, 0.9)), 1e-9)


# ---- colonies


def test_colonies_mask_is_hard_and_covers_part(ev):
    out = run(ev, "colonies", 256, size=0.06, amount=0.5)
    m = out["mask"]
    soft = ((m > 0.02) & (m < 0.98)).sum()
    hard = m > 0.5
    outline = (hard & ~(np.roll(hard, 1, 0) & np.roll(hard, -1, 0) & np.roll(hard, 1, 1)
                        & np.roll(hard, -1, 1))).sum()
    assert 0.1 < m.mean() < 0.6
    assert soft < 1.6 * outline         # an edge about one texel wide, not a blurred threshold


def test_colonies_amount_grows_and_merges(ev):
    covers = [float(run(ev, "colonies", 256, size=0.06, amount=a)["mask"].mean())
              for a in (0.2, 0.5, 1.0)]
    assert covers[0] < covers[1] < covers[2]
    assert covers[2] > 0.45


def test_colonies_id_and_random_follow_the_patches(ev):
    out = run(ev, "colonies", 256, size=0.06, amount=0.5)
    inside = out["mask"] > 0.5
    assert (out["id"][inside] > 0).all()
    assert len(np.unique(out["id"][inside])) > 20
    r = out["random"][inside]
    assert r.min() >= 0.0 and r.max() < 1.0 and r.std() > 0.15


def test_colonies_rim_sits_on_the_outline(ev):
    out = run(ev, "colonies", 256, size=0.08, amount=0.5, rim_width=0.01, edge=0.3)
    m, rim = out["mask"], out["rim"]
    assert rim[m == 0.0].max() == 0.0
    edge = (m > 0.5) & ((np.roll(m, 1, 0) < 0.5) | (np.roll(m, -1, 0) < 0.5)
                        | (np.roll(m, 1, 1) < 0.5) | (np.roll(m, -1, 1) < 0.5))
    deep = (m > 0.99) & (out["height"] > 0.55)
    assert rim[edge].mean() > 0.4
    assert rim[deep].mean() < 0.2


def test_colonies_follow_density(ev):
    n = 256
    dens = np.zeros((n, n), np.float32)
    dens[:, : n // 2] = 1.0
    out = run(ev, "colonies", n, {"density": dens}, size=0.05, amount=0.6, follow=1.0)
    m = out["mask"]
    left, right = m[:, 8: n // 2 - 8].mean(), m[:, n // 2 + 8: -8].mean()
    assert left > 0.2 and right < 0.01


def test_colonies_seam_with_density(ev):
    n = 256
    y, x = np.mgrid[0:n, 0:n] / n
    dens = (0.5 + 0.5 * np.cos(2 * np.pi * x) * np.sin(2 * np.pi * y)).astype(np.float32)
    out = run(ev, "colonies", n, {"density": dens}, size=0.05, amount=0.6)
    for o in ("mask", "height"):
        assert seam_rank(out[o]) < 1.5
        assert seam_rank(out[o].T) < 1.5


def brick_joints(n, rows=8, cols=4, width=0.012, ss=4):
    """Thin running-bond joints, about 14 % of the tile, box-filtered (ss x ss samples per texel)
    so the mask looks the same at every size."""
    m = n * ss
    y, x = (np.mgrid[0:m, 0:m] + 0.5) / m
    fy = (y * rows) % 1
    fx = (x * cols + 0.5 * (np.floor(y * rows) % 2)) % 1
    j = (np.minimum(fy, 1 - fy) < width * rows / 2) | (np.minimum(fx, 1 - fx) < width * cols / 2)
    return j.astype(np.float32).reshape(n, ss, n, ss).mean(axis=(1, 3)).astype(np.float32)


def pits(n, count=60, radius=0.008, seed=1):
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n
    out = np.zeros((n, n), np.float32)
    for cx, cy in np.random.default_rng(seed).random((count, 2)):
        dx = (x - cx + 0.5) % 1 - 0.5
        dy = (y - cy + 0.5) % 1 - 0.5
        out[dx * dx + dy * dy < radius * radius] = 1.0
    return out


@pytest.mark.parametrize("shape,follow", [("joints", 1.0), ("joints", 0.0), ("pits", 0.5)])
def test_colonies_thin_density_cover_follows_amount(ev, shape, follow):
    # density only moves each centre inside its cell and the keep test weighs the cell's density
    # mass against the colony's footprint, so the cover is the no-density cover times the
    # density's mean, also for thin joints and small pits (it used to be a fifth of it or less)
    n = 512
    dens = brick_joints(n) if shape == "joints" else pits(n)
    for a in (0.35, 0.5, 1.0):
        plain = float((run(ev, "colonies", n, size=0.05, amount=a)["mask"] > 0.5).mean())
        got = float((run(ev, "colonies", n, {"density": dens}, size=0.05, amount=a,
                         follow=follow)["mask"] > 0.5).mean())
        ratio = got / (plain * float(dens.mean()))
        assert 0.6 < ratio < 1.6, (shape, follow, a, got, plain, ratio)


def test_colonies_thin_density_stays_on_it(ev):
    n = 256
    dens = brick_joints(n)
    m = run(ev, "colonies", n, {"density": dens}, size=0.05, amount=0.7, follow=1.0)["mask"]
    assert m[dens > 0.5].mean() > 0.3          # joints well covered
    assert m[dens < 0.5].mean() < 0.01         # nothing on the bricks


def test_colonies_density_resolution(ev):
    # 512 vs 2048 box-averaged (the harness's sizes; the harness itself leaves density unbound):
    # centres move to sub-samples on a fixed 1/256-cell lattice, so the same colonies appear at
    # every size (0.005 measured on thin joints, 0.009 for the plain node)
    lo, hi = 512, 2048
    small = run(ev, "colonies", lo, {"density": brick_joints(lo)}, size=0.05, amount=0.6,
                follow=0.7)["mask"].astype(np.float64)
    big = run(ev, "colonies", hi, {"density": brick_joints(hi)}, size=0.05, amount=0.6,
              follow=0.7)["mask"].astype(np.float64)
    down = big.reshape(lo, hi // lo, lo, hi // lo).mean(axis=(1, 3))
    assert np.abs(down - small).mean() < 0.012


def test_colonies_textures_differ(ev):
    a = run(ev, "colonies", 128, texture="granular", grain=0.03)["interior"]
    b = run(ev, "colonies", 128, texture="cracked", grain=0.03)["interior"]
    c = run(ev, "colonies", 128, texture="smooth", grain=0.03)["interior"]
    assert np.abs(a - b).mean() > 0.05 and np.abs(b - c).mean() > 0.05
    assert (b < 0.05).mean() > 0.05      # cracked: thin cracks at 0


def test_colonies_rough_frays_without_growing(ev):
    # rough changes the drawing, not the amount: the outline gets much longer, the cover stays
    def outline(m):
        h = m > 0.5
        return (h != np.roll(h, 1, 0)).sum() + (h != np.roll(h, 1, 1)).sum()

    for kw in ({}, {"form": "rosette"}, {"cover": 0.4}):
        a = run(ev, "colonies", 1024, size=0.08, rough=0.0, **kw)["mask"]
        b = run(ev, "colonies", 1024, size=0.08, rough=0.5, **kw)["mask"]
        assert outline(b) > 1.2 * outline(a), kw
        assert abs(float(b.mean()) - float(a.mean())) < 0.02, kw


def test_colonies_rough_plates_are_no_flat_facets(ev):
    # rough 0: every plate is one flat facet; rough: each has a surface of its own, about as bright
    def flat(a):
        return float(((a > 0.5) & (np.abs(a - np.roll(a, 3, 1)) < 1e-4) & (np.abs(a - np.roll(a, 3, 0)) < 1e-4)).mean())

    old = run(ev, "colonies", 512, texture="cracked", grain=0.05, rough=0.0)["interior"]
    new = run(ev, "colonies", 512, texture="cracked", grain=0.05, rough=0.5)["interior"]
    assert flat(old) > 0.3 and flat(new) < 0.02, (flat(old), flat(new))
    assert abs(float(new.mean()) - float(old.mean())) < 0.06


# ---- seep


def joints(n, rows=4, width=2):
    src = np.zeros((n, n), np.float32)
    for r in range(rows):
        y = r * n // rows
        src[y: y + width] = 1.0
    return src


def test_seep_spreads_one_way(ev):
    n = 256
    src = joints(n, rows=2)
    up = run(ev, "seep", n, {"source": src}, angle=-90, length=0.1, fingers=0.0, edge=0.0)
    m = up["mask"]
    rows = m.mean(axis=1)
    # above the joint at row 128: stained; below it (rows 131..): clean until the next joint's reach
    assert rows[128 - 20] > 0.9
    assert rows[128 + 10] < 0.05
    assert rows[128 - int(0.1 * n) - 4] < 0.05
    down = run(ev, "seep", n, {"source": src}, angle=90, length=0.1, fingers=0.0, edge=0.0)
    assert down["mask"].mean(axis=1)[128 + 20] > 0.9


def test_seep_out_fades_and_front_is_crisp(ev):
    n = 256
    src = joints(n, rows=2)
    o = run(ev, "seep", n, {"source": src}, angle=-90, length=0.1, fingers=0.0, edge=0.0,
            falloff=1.0, front_width=0.02)
    col = o["out"][:, 40]
    assert col[126] > col[118] > col[108] > 0.0
    f = o["front"][:, 40]
    top = 128 - int(0.1 * n)
    assert f[top - 2: top + 3].max() > 0.6
    assert f[118:124].max() < 0.1


def test_seep_fingers_vary_the_reach(ev):
    n = 256
    src = joints(n, rows=1)
    even = run(ev, "seep", n, {"source": src}, length=0.15, fingers=0.0, edge=0.0)["mask"]
    fing = run(ev, "seep", n, {"source": src}, length=0.15, fingers=0.9, edge=0.0)["mask"]
    reach_even = even[n // 2:].sum(axis=0)         # rows above the joint at the tile top wrap
    reach_fing = fing[n // 2:].sum(axis=0)
    assert reach_even.std() < 2.0
    assert reach_fing.std() > 5.0


def test_seep_length_by_and_seam(ev):
    n = 256
    src = joints(n, rows=4)
    lb = np.zeros((n, n), np.float32)
    lb[:, : n // 2] = 1.0
    o = run(ev, "seep", n, {"source": src, "length_by": lb}, length=0.06)
    m = o["mask"]
    assert m[:, : n // 2 - 4].mean() > 2.5 * m[:, n // 2 + 4:].mean()
    full = run(ev, "seep", n, {"source": src}, length=0.06)
    assert seam_ratio(full["mask"]) < 1.5 and seam_ratio(full["mask"].T) < 1.5


# ---- motif helpers


def test_tiles_parity_is_a_checker(ev):
    out = run(ev, "tiles", 128, count=(4, 4), gap=0.0, bevel=0.0)
    par = out["parity"]
    assert set(np.unique(par)) == {0.0, 1.0}
    ids = out["id"]
    for k in np.unique(ids):
        assert len(np.unique(par[ids == k])) == 1
    # neighbours across a tile border always differ
    x = int(np.argmax(np.abs(np.diff(ids[64].astype(np.int64))) > 0))
    assert par[64, x] != par[64, x + 1]


def test_shape_lozenge_and_ellipse_take_length_and_width(ev):
    for kind in ("ellipse", "lozenge"):
        m = run(ev, "shape", 256, shape=kind, size=(0.6, 0.2), roundness=0.3)["mask"]
        cols = (m > 0.5).any(axis=0).sum()
        rows = (m > 0.5).any(axis=1).sum()
        assert abs(cols - 0.6 * 256) < 8, kind
        assert abs(rows - 0.2 * 256) < 8, kind
    loz = run(ev, "shape", 256, shape="lozenge", size=(0.6, 0.2), roundness=0.0)["mask"]
    ell = run(ev, "shape", 256, shape="ellipse", size=(0.6, 0.2))["mask"]
    assert loz.sum() < 0.8 * ell.sum()      # a rhombus is pointed, half its bounding box


def test_ramp_constant_picks_by_weight(ev):
    n = 256
    x = np.tile(((np.arange(n) + 0.5) / n).astype(np.float32), (n, 1))
    stops = [(0.0, "#ffffff"), (0.5, "#000000"), (0.85, "#ff0000")]
    d = get_registry().lookup("ramp")
    tab = d.full_params({"stops": [[p, *rgb] for p, rgb in
                                   ((0.0, (1, 1, 1)), (0.5, (0, 0, 0)), (0.85, (1, 0, 0)))],
                         "interpolation": "constant"})
    out = P.run_node(ev, d, tab, {"x": x}, (n, n))["out"]
    white = (out[..., 1] > 0.99).mean()
    black = (out[..., 0] < 0.01).mean()
    red = ((out[..., 0] > 0.99) & (out[..., 1] < 0.01)).mean()
    assert abs(white - 0.5) < 0.01 and abs(black - 0.35) < 0.01 and abs(red - 0.15) < 0.01
    assert stops  # documented form in docs/language.md
