"""plants: what the generated node checks cannot see: plants grow from their root, stay whole, and have no corners."""

from types import SimpleNamespace

import numpy as np
import pytest

from patina.tex.reference import plants as P

BASE = dict(lean=0.0, angle=270.0, habit="creeper", count=12, size=0.12, scale=(0.5, 1.0), leaf=0.012, fullness=0.5, upright=0.3, dead=0.3, leaves=1.0, seed=3)


def ctx(n):
    return SimpleNamespace(size=(n, n), seed=np.uint32(1))


def params(n=256, **kw):
    p = {**BASE, **kw}
    return {**p, "size": p["size"] * n, "leaf": p["leaf"] * n}


def render(n=256, inputs=None, **kw):
    return P.plants(ctx(n), inputs or {}, params(n, **kw))


def parts(**kw):
    return P.grown(ctx(256), params(**kw))[0].astype(np.float64)


@pytest.mark.parametrize("habit", ["grass", "creeper", "rosette"])
def test_a_plant_reaches_as_far_as_size_says(habit):
    q = parts(habit=habit, scale=(1.0, 1.0), leaf=0.006)
    d = q[:, 0:2] + q[:, 4:6] - q[:, 16:18]                          # the end of each part, from the root of its plant
    d = np.hypot(*(d - np.round(d)).T)
    far = np.array([d[q[:, 14] == k].max() for k in np.unique(q[:, 14])])
    assert 0.45 * 0.12 < np.median(far) < 1.15 * 0.12 and far.max() < 1.45 * 0.12


def test_stems_have_no_corners():
    """Where two pieces of a stem meet, the one goes on in the direction in which the other ended."""
    q = parts()
    s = q[q[:, 7] == P.STEM]
    end, start = (s[:, 0:2] + s[:, 4:6]) % 1, s[:, 0:2] % 1
    met = 0
    for i in range(len(s) - 1):
        d = end[i] - start
        j = np.nonzero(np.hypot(*(d - np.round(d)).T) < 1e-6)[0]
        for k in j[j != i][:1]:
            a, b = s[i, 4:6] - s[i, 2:4], s[k, 2:4]                  # direction at the end, at the start
            assert a @ b / np.hypot(*a) / np.hypot(*b) > 0.999
            met += 1
    assert met > 100


def test_no_two_plants_are_alike_and_none_is_mirrored_from_a_stamp():
    q = parts(habit="grass", fullness=0.3)
    shape = [np.sort(np.hypot(*q[q[:, 14] == k][:, 4:6].T))[-5:] for k in np.unique(q[:, 14])]
    d = [np.abs(a - b).max() for i, a in enumerate(shape) for b in shape[:i]]
    assert len(shape) == 12 and min(d) > 1e-4


@pytest.mark.parametrize("habit", ["grass", "creeper"])
def test_a_plant_grows_to_one_side_and_no_two_to_the_same(habit):
    """An even star is what gives a made plant away: the middle of a real one lies beside its root."""
    q = parts(habit=habit, count=40, size=0.05, leaf=0.004, scale=(1.0, 1.0))
    d = q[:, 0:2] + q[:, 4:6] - q[:, 16:18]
    d -= np.round(d)
    who = np.unique(q[:, 14])
    off = np.array([np.hypot(*d[q[:, 14] == k].mean(0)) / np.hypot(*d[q[:, 14] == k].T).mean() for k in who])
    n = np.array([(q[:, 14] == k).sum() for k in who])
    assert np.median(off) > 0.35 and np.percentile(off, 80) - np.percentile(off, 20) > 0.15 and n.max() > 2 * n.min()


def test_leaves_lie_flat_and_never_stand_as_walls():
    """The step from the ground onto a blade is a small share of its width, however high the plant is."""
    for habit in ("grass", "creeper", "litter"):
        o = render(1024, habit=habit, size=0.12, leaf=0.008, upright=0.8)
        edge = (o["id"] > 0) & (np.roll(o["id"], 1, 1) == 0)
        step = o["height"][edge] * 0.12 / 0.008                      # in leaf widths
        assert step.max() < 3.6 and np.median(step) < 1.5, (habit, step.max(), np.median(step))


def test_edges_are_soft_and_thin_blades_cover_a_texel_in_part():
    """The share of the ground covered is the same at every size, also when a blade is thinner than a texel."""
    share = [render(n, habit="grass", leaf=0.003)["leaf"].mean() for n in (128, 256, 512, 1024)]
    assert np.ptp(share) < 0.06 * share[-1], share
    leaf = render(512, habit="rosette", leaf=0.03)["leaf"]
    assert ((leaf > 0.05) & (leaf < 0.95)).sum() > 200


def test_dead_leaves_are_the_low_and_outer_ones():
    none, some = parts(habit="rosette", dead=0.0), parts(habit="rosette", dead=0.4)
    assert none[:, 21].max() == 0 and 0.1 < (some[:, 21] == 1).mean() < 0.6
    long = np.hypot(*some[:, 4:6].T)
    assert long[some[:, 21] == 1].mean() > 1.1 * long[some[:, 21] < 1].mean()
    g = parts(habit="grass", dead=0.4)
    assert g[g[:, 20] > 0.5][:, 9].mean() < 0.6 * g[g[:, 20] == 0][:, 9].mean()


def test_density_keeps_or_drops_whole_plants():
    n, half = 256, np.zeros((256, 256), np.float32)
    half[:, : n // 2] = 1
    full, some, none = render(), render(inputs={"density": half}), render(inputs={"density": half * 0})
    assert none["id"].max() == 0 and none["height"].max() == 0
    q = parts()
    left = set(np.unique(q[q[:, 16] < 0.5][:, 14]).astype(int))
    assert set(np.unique(some["plant"])) - {0} == left & set(np.unique(full["plant"]))


def test_bare_twigs_and_masks():
    bare, green = render(leaves=0.0), render()
    assert bare["leaf"].max() == 0 and bare["stem"].mean() > 0.002
    both = green["leaf"] + green["stem"]
    assert ((both > 0) == (green["id"] > 0)).all() and both.max() < 1 + 1e-6


def test_every_part_is_listed_in_every_cell_it_touches():
    q, _ = P.grown(ctx(256), params())
    table, g, first, start = P.build_table(q, BASE["leaf"], 1 / 256)
    lists = table[first:start].ravel()
    heads = table[:first].reshape(-1, 2)
    out = render()
    y, x = np.nonzero(out["id"])
    for i in range(0, len(y), 37):
        a, n = heads[int((y[i] + 0.5) / 256 * g) * g + int((x[i] + 0.5) / 256 * g)].astype(int)
        assert out["id"][y[i], x[i]] - 1 in lists[a: a + n]


def test_too_many_leaves_stop_at_the_limit(monkeypatch):
    monkeypatch.setattr(P, "LIMIT", 3000)
    P.grow.cache_clear()
    q, done = P.grown(ctx(256), params(count=1000))
    P.grow.cache_clear()
    assert done < 1000 and 3000 <= len(q) < 3000 + 64 * 2000


def test_lean_turns_the_blades_one_way_and_nothing_else():
    plain, same = parts(habit="grass"), parts(habit="grass", lean=0.0, angle=90.0)
    assert np.array_equal(plain, same)
    for angle, way in ((270.0, (0, 1)), (0.0, (1, 0)), (90.0, (0, -1))):                  # image rows run down
        q = parts(habit="grass", lean=0.8, angle=angle)
        d = q[:, 4:6] / np.maximum(np.linalg.norm(q[:, 4:6], axis=1, keepdims=True), 1e-9)
        assert (d @ np.array(way)).mean() > 0.75 and len(q) == len(plain)
    assert abs((plain[:, 4:6] / np.linalg.norm(plain[:, 4:6], axis=1, keepdims=True)).mean(0)).max() < 0.4
