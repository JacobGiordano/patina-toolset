"""stone_faces and fill_joints: stones jut out of ragged joints, on the ids of any layout, without a seam."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from patina.tex.reference import fill_joints as J, stone_faces as S

N = 256
FACE = dict(size=0.12, proud=0.5, uneven=0.5, broken=0.6, rough=0.5, layered=0.3, pitted=0.3, ragged=1.0, worn=0.0, cracks=0.3, joint=0.0, seed=1)
FILL = dict(size=0.12, fill=0.5, smear=0.4, shrunk=0.3, sandy=0.5, grain=0.006, cracks=0.4, film=0.5, sag=0.0, seed=2)


def blocks(n=N, gap=10):
    """Four by four square stones with a gap, some of them over the border of the tile."""
    y, x = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    c = n // 4
    x, y = (x + c // 2) % n, (y + c // 2) % n
    on = (x % c >= gap // 2) & (x % c < c - gap // 2) & (y % c >= gap // 2) & (y % c < c - gap // 2)
    return np.where(on, 1 + x // c + 4 * (y // c), 0).astype(np.uint32)


def faces(ids=None, extra=None, **kw):
    p = {**FACE, **kw}
    return S.stone_faces(SimpleNamespace(size=(N, N), seed=np.uint32(1)), {"id": blocks() if ids is None else ids, **(extra or {})}, {**p, "size": p["size"] * N, "joint": p["joint"] * N})


def joints(s, **kw):
    p = {**FILL, **kw}
    return J.fill_joints(SimpleNamespace(size=(N, N), seed=np.uint32(1)), {"height": s["height"], "id": s["id"]}, {**p, "size": p["size"] * N, "grain": p["grain"] * N})


def test_stones_jut_out_of_the_mortar():
    s = faces()
    j = joints(s)
    ids = blocks()
    inside = [np.median(j["height"][(ids == i) & (j["stone"] > 0.5)]) for i in range(1, 17)]
    mortar = np.median(j["height"][j["stone"] < 0.5])
    assert min(inside) > mortar + 0.03 and np.std(inside) > 0.02                  # every one, and not all alike
    assert np.array_equal(j["height"], np.maximum(j["height"], j["fill"])) and (j["height"] >= s["height"] - 1e-6).all()


def test_the_outline_is_torn_and_the_piece_reaches_past_it():
    drawn = blocks()
    straight, torn = faces(ragged=0.0)["id"], faces(ragged=1.0)
    off = [np.mean((q != 0) != (drawn != 0)) for q in (straight, torn["id"])]
    assert off[0] < 0.01 and 0.02 < off[1] < 0.2
    assert (torn["piece"] != 0).all() and np.array_equal(torn["piece"][torn["id"] != 0], torn["id"][torn["id"] != 0])


def test_smear_climbs_the_edges_and_not_the_middle():
    s = faces()
    clean, daubed = joints(s, smear=0.0), joints(s, smear=1.0)
    rim = (s["edge"] > 0.3) & (s["id"] != 0)
    assert daubed["stone"][rim].mean() < clean["stone"][rim].mean() - 0.1
    y, x = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    middle = (abs(x % 64 - 0) < 10) & (abs(y % 64 - 0) < 10)
    assert daubed["stone"][middle].mean() > 0.97


def test_crumbs_join_a_real_stone():
    ids = blocks()
    ids[40:43, 40:43] = 99                                                        # three texels: no stone
    ids[100, 5] = 98
    assert not np.isin([98, 99], faces(ids)["piece"]).any()


def test_joint_opens_pieces_that_touch():
    ids = blocks(gap=0)
    assert (faces(ids, ragged=0.0)["id"] != 0).all()
    open_ = faces(ids, ragged=0.0, joint=8 / N)["id"] == 0
    assert 0.15 < open_.mean() < 0.35                                             # 8 of 64 texels each way


def test_measured_fields_steer_stone_by_stone():
    ids = blocks()
    out = np.where(ids % 2 == 0, 0.9, 0.2).astype(np.float32)
    s = faces(ids, {"out": out}, broken=0.2)
    assert np.median(s["height"][(ids != 0) & (ids % 2 == 0)]) > np.median(s["height"][(ids != 0) & (ids % 2 == 1)]) + 0.15
    flat, split = (faces(ids, {"bedding": np.full((N, N), v, np.float32)})["height"] for v in (0.0, 1.0))
    grain = [np.abs(np.diff(h, axis=0))[ids[1:] != 0].mean() / np.abs(np.diff(h, axis=1))[ids[:, 1:] != 0].mean() for h in (flat, split)]
    assert grain[1] > 1.25 * grain[0]                                             # beds lie flat: steps from top to bottom, not along


@pytest.mark.parametrize("axis", (0, 1))
def test_no_seam(axis):
    s = faces()
    j = joints(s)
    for f in (s["height"], s["tone"], j["height"], j["tone"], j["stone"]):
        step = np.abs(f - np.roll(f, 1, axis)).mean(axis=1 - axis)
        like = step[np.arange(0, N, 64)]                                          # the border and the lines that cross the stones in the same way
        assert step[0] < 1.5 * np.median(step) and like[0] < 1.6 * like[1:].mean()


def test_no_stones_at_all():
    s = faces(np.zeros((N, N), np.uint32))
    j = joints(s)
    assert (s["id"] == 0).all() and (j["stone"] < 0.01).all() and np.isfinite(j["height"]).all()
