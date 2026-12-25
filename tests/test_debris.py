"""debris: pieces that rest on each other, whole pieces, density and ground."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from patina.tex.reference import debris as D

BASE = dict(size=0.12, smallest=0.006, wide=0.08, amount=1.0, small=0.6, split=0.35, chips=0.25, angle=0.0, stray=1.0, bend=0.25, torn=0.8, chipped=0.35, patchy=0.5, seed=3)


def heap(n=256, inputs=None, **kw):
    p = {**BASE, **kw}
    return D.debris(SimpleNamespace(size=(n, n), seed=np.uint32(1)), inputs or {}, {**p, "size": p["size"] * n, "smallest": p["smallest"] * n})


def test_small_litter_falls_first_and_a_few_small_pieces_last():
    r = [x["radius"] for x in D.sizes(0.12, 0.006, 0.08, 1.0, 0.6, 1024)]
    k = r.index(max(r))
    assert r[:k + 1] == sorted(r[:k + 1]) and k >= 3 and 0 < len(r) - k - 1 <= 3 and max(r[k + 1:]) <= 0.25 * max(r)
    ids = [(x["first"], x["first"] + x["cells"] ** 2 * x["tries"]) for x in D.sizes(0.12, 0.006, 0.08, 1.0, 0.6, 1024)]
    ids.sort()
    assert ids[0][0] == 1 and all(a[1] == b[0] for a, b in zip(ids, ids[1:]))    # no number twice
    coarse, fine = ({x["level"]: x for x in D.sizes(0.12, 0.002, 0.08, 1.0, 0.6, n)} for n in (256, 4096))
    assert len(fine) > len(coarse) and all(fine[k] == x for k, x in coarse.items())     # the same pieces at every resolution


def test_a_piece_lies_on_what_is_under_it():
    n = 256
    x = (np.arange(n) + 0.5) / n
    wall = np.tile(np.where(np.abs(x - 0.5) < 0.06, 1.0, 0.0), (n, 1)).astype(np.float32)        # a ridge that runs from top to bottom
    lone = dict(smallest=0.12, chips=0.0, split=0.0, bend=0.0, chipped=0.0, patchy=0.0, stray=0.05, amount=0.4, wide=0.12)
    on_ridge, on_flat = heap(inputs={"ground": wall}, **lone), heap(**lone)
    assert np.array_equal(on_flat["id"][:, :8], on_ridge["id"][:, :8])            # the same pieces fall at the same places
    lifted = []
    for i in np.unique(on_flat["id"])[1:]:
        m, u = on_ridge["id"] == i, on_flat["id"] == i
        if m[:, 118:138].sum() > 30 and u.sum() > 200:                             # one that crosses the ridge
            off = m & (wall < 0.5)
            if off.sum() > 60:
                lifted.append(np.median(on_ridge["height"][off]) - np.median(on_flat["height"][u]))
    assert len(lifted) >= 3 and np.median(lifted) > 0.3                           # it bridges: its free ends are up in the air as well


def test_pieces_cover_each_other_whole():
    q = heap(amount=1.5)
    on = q["cover"] > 0
    assert set(np.unique(q["cover"])) == {0.0, 1.0} and np.array_equal(on, q["id"] > 0)
    big = [i for i in np.unique(q["id"][q["large"] > 0.55])]
    # inside a piece the height runs on: the jumps are at its border
    dx = np.abs(np.diff(q["height"], axis=1))
    same = (np.diff(q["id"].astype(np.int64), axis=1) == 0) & on[:, 1:]
    assert len(big) >= 5 and np.median(dx[~same]) > 4 * np.median(dx[same])


def test_density_keeps_or_drops_whole_pieces():
    d = np.zeros((256, 256), np.float32)
    d[:128] = 1
    part, full = heap(inputs={"density": d}, patchy=0.0), heap(patchy=0.0)
    lost = part["id"][:90]
    assert (lost == full["id"][:90]).mean() > 0.97 and part["cover"][170:215].max() == 0


@pytest.mark.parametrize("kw, more", [(dict(amount=0.3), dict(amount=2.0)), (dict(small=0.0), dict(small=1.0))])
def test_amounts_do_what_they_say(kw, more):
    assert heap(**kw)["cover"].mean() + 0.1 < heap(**more)["cover"].mean()


def test_stray_and_angle_lay_them_one_way():
    def slope(q):
        h = q["height"]
        return np.abs(np.diff(h, axis=0)).mean() / np.abs(np.diff(h, axis=1)).mean()

    kw = dict(stray=0.1, chips=0.0, bend=0.1)
    assert slope(heap(angle=0.0, **kw)) > 1.6 and slope(heap(angle=90.0, **kw)) < 1 / 1.6 and 0.8 < slope(heap(chips=0.0)) < 1.25


def test_chipped_pieces_lose_wood_from_their_sides_and_faces():
    whole, hurt = (heap(640, smallest=0.12, wide=0.15, chips=0.0, split=1.0, patchy=0.0, chipped=x) for x in (0.0, 1.0))
    assert 0.7 * whole["cover"].mean() < hurt["cover"].mean() < 0.97 * whole["cover"].mean()       # slivers are gone, the pieces are still there
    assert hurt["end"].mean() > 1.3 * whole["end"].mean()                                          # and fresh wood shows where flakes came off


def test_colour_changes_along_a_piece():
    a = heap(smallest=0.12, patchy=0.0)
    inside = [a["tint"][a["id"] == i] for i in np.unique(a["id"]) if i and (a["id"] == i).sum() > 200]
    assert np.mean([x.std() for x in inside]) > 0.06 and abs(a["tint"][a["cover"] > 0].mean() - 0.5) < 0.06
