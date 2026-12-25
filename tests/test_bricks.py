"""brick_faces: bricks of their own on the ids of any layout, inside their outline, broken where chip says so; fill_joints(sag=) hangs between them."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from patina.core.registry import get_registry
from patina.tex.reference import brick_faces as B, fill_joints as J

N = 256
SIZE = 0.21                                                                       # height of a brick: 54 of 256 texels
FACE = dict(size=SIZE, proud=0.5, uneven=0.5, chips=0.5, spalled=0.25, cracks=0.5, rough=0.5, worn=0.0, joint=0.0, seed=1)
FILL = dict(size=SIZE, fill=0.5, smear=0.0, shrunk=0.0, sandy=0.5, grain=0.01, cracks=0.0, film=0.5, sag=0.0, seed=2)


def wall(n=N, gap=10, upright=False):
    """Two bricks by four courses, every second course half a brick on, over the border of the tile."""
    y, x = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    if upright:
        x, y = y, x
    c = 4 * y // n
    x = (x + c % 2 * n // 4) % n
    on = (y % (n // 4) >= gap) & (x % (n // 2) >= gap)
    return np.where(on, 1 + 2 * c + 2 * x // n, 0).astype(np.uint32)


def faces(ids=None, n=N, **kw):
    p = {**FACE, **kw}
    return B.brick_faces(SimpleNamespace(size=(n, n), seed=np.uint32(1)), {"id": wall(n) if ids is None else ids}, {**p, "size": p["size"] * n, "joint": p["joint"] * n})


def joints(s, **kw):
    p = {**FILL, **kw}
    return J.fill_joints(SimpleNamespace(size=(N, N), seed=np.uint32(1)), {"height": s["height"], "id": s["id"]}, {**p, "size": p["size"] * N, "grain": p["grain"] * N})


@pytest.mark.parametrize("kw", ({}, dict(chips=1.0, spalled=1.0, cracks=1.0, rough=1.0, uneven=1.0, worn=0.5), dict(joint=0.02, seed=5)))
def test_shader_and_reference_agree_on_large_bricks(kw, gpu_device):
    """the generated check draws bricks a few texels high, where folds and pits have faded out"""
    from patina.testing import properties as P

    d = P.concrete(get_registry().lookup("brick_faces"))
    params = d.full_params({**FACE, **kw})
    got = P.run_node(P.Evaluator(gpu_device), d, params, {"id": wall()}, (N, N))
    ctx = P._ctx((N, N), decl=d)
    want = d.reference_fn()(ctx, {"id": wall()}, d.kernel_values(params, ctx))
    for o in d.outputs:
        if d.outputs[o] == "Id":
            assert np.mean(got[o] != want[o]) < 1e-3, o
        else:
            assert np.abs(got[o] - want[o]).max() < 2e-3, o


def test_every_brick_stands_out_and_no_two_are_alike():
    ids, s = wall(), faces()
    top = [np.median(s["height"][ids == i]) for i in range(1, 9)]
    bump = [np.std(s["height"][ids == i]) for i in range(1, 9)]
    assert min(top) > 0.08 and np.std(top) > 0.01                                 # of a brick's height
    assert max(bump) > 1.2 * min(bump)
    a, b = (s["tone"][ids == i][:4000] for i in (1, 2))
    assert abs(np.corrcoef(a, b)[0, 1]) < 0.2


def test_no_brick_over_the_mortar():
    ids = wall()
    for seed in range(3):
        s = faces(uneven=1.0, seed=seed)
        assert np.mean(s["id"][ids == 0] != 0) < 0.05                             # crumbs on the edge
        off = lambda r: np.all([np.roll(ids, (a, b), (0, 1)) == 0 for a in range(-r, r + 1) for b in range(-r, r + 1)], axis=0)
        assert not s["id"][off(2)].any() and (s["height"][off(4)] < 0).all()


def test_chips_open_the_brick_where_it_is_low():
    whole, hurt = faces(chips=0.0, spalled=0.0, rough=0.0), faces(chips=1.0, spalled=0.0)
    face = np.roll(wall(), 6, 0) * np.roll(wall(), -6, 0) * np.roll(wall(), 6, 1) * np.roll(wall(), -6, 1) != 0
    assert whole["chip"][face].max() < 0.01 and hurt["chip"][wall() != 0].mean() > 0.05
    broken = hurt["chip"] > 0.9
    assert np.median(hurt["height"][broken]) < np.median(hurt["height"][(hurt["chip"] < 0.1) & (wall() != 0)]) - 0.03


def test_spalled_is_a_share_of_the_bricks():
    ids = wall()
    lost = lambda v: sum((faces(chips=0.0, spalled=v, seed=3)["chip"][ids == i] > 0.5).mean() > 0.1 for i in range(1, 9))
    assert lost(0.0) == 0 and lost(1.0) >= 7 and lost(0.0) <= lost(0.5) <= lost(1.0)


def test_a_sliver_belongs_to_the_mortar():
    ids = wall()
    ids[70:120, 0:10] = 99                                                        # as high as a brick, a fifth as wide
    assert not (faces(ids)["piece"] == 99).any()


def test_marks_run_lengthwise():
    grain = lambda h, on: np.abs(np.diff(h, axis=0))[on[1:]].mean() / np.abs(np.diff(h, axis=1))[on[:, 1:]].mean()
    for upright in (False, True):
        ids = wall(upright=upright)
        on = np.roll(ids, 8, 0) * np.roll(ids, -8, 0) * np.roll(ids, 8, 1) * np.roll(ids, -8, 1) != 0
        g = grain(faces(ids, chips=0.0, cracks=1.0, rough=1.0)["height"], on)
        assert g < 0.95 if upright else g > 1.05


def test_the_wall_may_be_shifted():
    """all of a brick is drawn in its own frame: a shifted layout gives the same bricks, also over the border"""
    a, b = faces(), faces(np.roll(wall(), (31, 77), (0, 1)))
    assert np.abs(np.roll(a["height"], (31, 77), (0, 1)) - b["height"]).max() < 2e-3


def test_the_mortar_hangs_between_the_bricks():
    s = faces()
    level, hung = joints(s), joints(s, sag=1.0)
    y, x = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    middle, rim = (y % 64 == 5), (y % 64 == 1) & (wall() == 0)
    drop = level["fill"] - hung["fill"]
    assert drop.min() > -1e-6 and drop[middle].mean() > 1.3 * drop[rim].mean() > 0
    assert np.array_equal(joints(s)["height"], level["height"])


def test_no_bricks_at_all():
    s = faces(np.zeros((N, N), np.uint32))
    assert (s["id"] == 0).all() and all(np.isfinite(v).all() for v in s.values())
