"""colonies growth options (natural growth idioms): rosette and cushion forms, the tufted interior,
porosity, stretch, cover and the radial output. Behaviour the generated property tests cannot see,
plus explicit GPU-vs-numpy checks for each option (the harness only fuzzes them)."""

import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P

from test_colonies import brick_joints, seam_rank


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def run(ev, n=256, inputs=None, **params):
    d = get_registry().lookup("colonies")
    return P.run_node(ev, d, d.full_params(params), inputs or {}, (n, n))


def reference(n=128, inputs=None, **params):
    d = P.concrete(get_registry().lookup("colonies"))
    full = d.full_params(params)
    ctx = P._ctx((n, n), decl=d)
    return d.reference_fn()(ctx, inputs or {}, d.kernel_values(full, ctx))


def ramp(n):
    return np.tile(((np.arange(n) + 0.5) / n).astype(np.float32)[:, None], (1, n))


OPTIONS = [
    dict(form="rosette", lobes=0.8, edge=0.3),
    dict(form="cushion", texture="tufted", grain=0.03),
    dict(stretch=4, direction="y"),
    dict(stretch=3, direction="x", form="rosette"),
    dict(porosity=0.6, grain=0.03),
    dict(cover=0.5),
    dict(cover=0.7, porosity=0.5, grain=0.03, form="cushion"),
]


@pytest.mark.parametrize("opts", OPTIONS, ids=lambda o: "-".join(f"{k}{v}" for k, v in o.items()))
@pytest.mark.parametrize("with_density", [False, True])
def test_growth_options_match_reference(ev, opts, with_density):
    n = 128
    inputs = {"density": ramp(n)} if with_density else {}
    params = dict(size=0.08, amount=0.5, follow=0.6, **opts)
    got = run(ev, n, inputs, **params)
    want = reference(n, inputs, **params)
    for o in ("mask", "rim", "height", "interior", "radial", "random"):
        diff = np.abs(np.asarray(got[o], np.float64) - np.asarray(want[o], np.float64))
        assert diff.max() <= 2e-3, (o, float(diff.max()))
    assert (np.asarray(got["id"]) == np.asarray(want["id"])).all()


def test_radial_runs_from_centre_to_outline(ev):
    out = run(ev, 256, size=0.08, amount=0.4, edge=0.0)
    m, r = out["mask"], out["radial"]
    assert r.min() >= 0.0 and r.max() <= 1.0
    inside = m > 0.99
    edge = (m > 0.5) & ((np.roll(m, 1, 0) < 0.5) | (np.roll(m, -1, 0) < 0.5)
                        | (np.roll(m, 1, 1) < 0.5) | (np.roll(m, -1, 1) < 0.5))
    assert r[inside].min() < 0.1                 # colony centres
    assert r[edge].mean() > 0.75                 # the outline
    assert (r[m < 0.01] > 0.99).mean() > 0.9     # outside: 1


def perimeter(m):
    h = m > 0.5
    return int((h != np.roll(h, 1, 0)).sum() + (h != np.roll(h, 1, 1)).sum())


def test_rosette_has_radial_lobes(ev):
    base = dict(size=0.1, levels=1, amount=0.4, edge=0.0, lobes=0.8)
    patch = run(ev, 256, **base)["mask"]
    rose = run(ev, 256, form="rosette", **base)["mask"]
    # notched lobes make a longer outline for the area they cover
    assert perimeter(rose) / rose.sum() > 1.12 * perimeter(patch) / patch.sum()


def test_cushion_domes_per_colony(ev):
    out = run(ev, 256, form="cushion", texture="tufted", size=0.08, amount=0.8, grain=0.02,
              rim_width=0.002)
    m, h, r = out["mask"], out["height"], out["radial"]
    inside = m > 0.99
    centre = inside & (r < 0.3)
    rim = inside & (r > 0.8)
    assert h[centre].mean() > 1.5 * h[rim].mean()
    flat = run(ev, 256, size=0.08, amount=0.8, grain=0.02, rim_width=0.002)
    # a patch is a plateau: its height hardly falls towards the outline
    fi = flat["mask"] > 0.99
    fr = flat["radial"]
    assert flat["height"][fi & (fr < 0.3)].mean() < 1.25 * flat["height"][fi & (fr > 0.8)].mean()


def test_tufted_interior_has_dark_gaps(ev):
    i = run(ev, 128, texture="tufted", grain=0.03)["interior"]
    assert i.min() >= 0.0 and i.max() <= 1.0
    assert (i < 0.2).mean() > 0.1 and (i > 0.5).mean() > 0.1


def test_porosity_opens_towards_the_outline(ev):
    base = dict(size=0.1, amount=0.4, edge=0.0, grain=0.012)
    solid = run(ev, 512, **base)
    por = run(ev, 512, porosity=0.6, **base)
    r = solid["radial"]
    inner = (solid["mask"] > 0.99) & (r < 0.4)
    outer = (solid["mask"] > 0.99) & (r > 0.7) & (r < 0.95)
    gaps_in = 1 - por["mask"][inner].mean()
    gaps_out = 1 - por["mask"][outer].mean()
    assert gaps_out > gaps_in + 0.15             # speckled edge, denser centre
    assert gaps_in < 0.45
    assert por["mask"].mean() < solid["mask"].mean()


def test_stretch_elongates(ev):
    out = run(ev, 256, stretch=5, direction="y", size=0.05, amount=0.4, edge=0.2)
    h = out["mask"] > 0.5
    # mean run length down vs across
    def runs(a):
        starts = (a & ~np.roll(a, 1, 0)).sum()
        return a.sum() / max(int(starts), 1)
    assert runs(h) > 2 * runs(h.T)


@pytest.mark.parametrize("kind", ["none", "joints", "ramp"])
@pytest.mark.parametrize("cover", [0.2, 0.6, 0.9])
def test_cover_sets_the_share(ev, kind, cover):
    n = 256
    dens = {"none": None, "joints": brick_joints(n), "ramp": ramp(n)}[kind]
    inputs = {} if dens is None else {"density": dens}
    m = run(ev, n, inputs, cover=cover, size=0.04, follow=0.8, amount=0.7)["mask"]
    target = cover * (1.0 if dens is None else float(dens.mean()))
    assert abs(m.mean() / target - 1) < 0.12, (m.mean(), target)


@pytest.mark.parametrize("porosity", [0.3, 0.6])
def test_cover_counts_the_grains(ev, porosity):
    n = 256
    for dens in (None, brick_joints(n)):
        inputs = {} if dens is None else {"density": dens}
        m = run(ev, n, inputs, cover=0.6, porosity=porosity, grain=0.012, size=0.04, follow=0.8,
                amount=0.7)["mask"]
        target = 0.6 * (1.0 if dens is None else float(dens.mean()))
        assert abs(m.mean() / target - 1) < 0.15, (porosity, m.mean(), target)


def wave(n):
    y, x = np.mgrid[0:n, 0:n] / n
    return (0.5 + 0.5 * np.cos(2 * np.pi * x) * np.sin(2 * np.pi * y)).astype(np.float32)


def test_cover_is_resolution_stable_and_seamless(ev):
    lo = run(ev, 256, {"density": brick_joints(256)}, cover=0.5, porosity=0.4, size=0.04,
             follow=0.7)["mask"]
    hi = run(ev, 1024, {"density": brick_joints(1024)}, cover=0.5, porosity=0.4, size=0.04,
             follow=0.7)["mask"]
    assert abs(float(lo.mean()) - float(hi.mean())) < 0.01
    for n in (256, 512):
        out = run(ev, n, {"density": wave(n)}, cover=0.5, porosity=0.4, size=0.05, follow=0.6,
                  form="cushion", stretch=2)
        for o in ("mask", "height", "radial"):
            assert seam_rank(out[o]) < 1.5 and seam_rank(out[o].T) < 1.5, o


def test_default_is_unsplit():
    # the default path keeps the original kernels' arithmetic (bit-identical outputs)
    from patina.tex.reference.colonies import split_mode
    d = get_registry().lookup("colonies")
    assert not split_mode(d.full_params({}))
    assert split_mode(d.full_params({"cover": 0.3}))
    assert split_mode(d.full_params({"porosity": 0.1}))
    assert split_mode(d.full_params({"form": "cushion"}))
    assert not split_mode(d.full_params({"form": "rosette", "stretch": 3}))
