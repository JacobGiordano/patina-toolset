"""rub_off: what the generated node checks cannot see: the share, tops first, the painted area, holes, together with peel_off."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from patina.tex.reference.fractal import noise
from patina.tex.reference.aggregate import grid
from patina.tex.reference.rub_off import rub_off

BASE = dict(amount=0.25, size=0.03, patch=0.2, tops=1.0, patchy=0.7, edge=0.02, thick=0.03, seed=3)
N = 256


def bumps(n=N):
    U, V = grid((n, n))
    return (0.5 + 0.5 * noise(np.uint32(5), U, V, 24, np.float32(n), 3, 0.5)).astype(np.float32)


def rub(inputs=None, n=N, **kw):
    p = {**BASE, **kw}
    return rub_off(SimpleNamespace(size=(n, n), seed=np.uint32(1)), {"height": bumps(n), **(inputs or {})}, {**p, **{k: p[k] * n for k in ("size", "patch", "edge")}})


@pytest.mark.parametrize("amount", [0.0, 0.1, 0.4, 0.8, 1.0])
def test_amount_is_the_share_worn_away(amount):
    assert 1 - rub(amount=amount)["coat"].mean() == pytest.approx(amount, abs=0.02)


def test_tops_go_first():
    h = bumps()
    high, low = h > np.percentile(h, 80), h < np.percentile(h, 20)
    c, even = rub(patchy=0.2)["coat"], rub(patchy=0.2, tops=0.0)["coat"]
    assert c[high].mean() + 0.3 < c[low].mean() and abs(even[high].mean() - even[low].mean()) < 0.12


def test_paint_stays_in_the_painted_area_with_a_torn_border():
    area = np.zeros((N, N), np.float32)
    area[80:160] = 1.0
    c = rub({"area": area}, amount=0.1)["coat"]
    assert c[:66].max() == 0 and c[174:].max() == 0 and c[95:145].mean() > 0.8
    first = np.argmax(c > 0.5, axis=0)
    assert 1.0 < first.std() < 6.0                                               # ragged, but still a line


def test_no_paint_in_a_hole_and_none_goes_where_density_is_zero():
    hole = np.zeros((N, N), np.float32)
    hole[100:120, 100:120] = 1.0
    assert rub({"hole": hole})["coat"][102:118, 102:118].max() == 0
    d = np.ones((N, N), np.float32)
    d[:, :128] = 0.0
    c = rub({"density": d}, amount=0.3)["coat"]
    assert c[:, :128].mean() > 0.99 and c[:, 128:].mean() < 0.5


def test_each_stone_has_its_own_luck():
    ident = (np.arange(N) // 32)[None, :] + 8 * (np.arange(N) // 32)[:, None] + 1
    c = rub({"id": ident.astype(np.uint32), "height": np.zeros((N, N), np.float32)}, patchy=0.0, tops=2.0, amount=0.5)["coat"]
    share = np.array([c[ident == i].mean() for i in range(1, 65)])
    assert np.mean((share < 0.1) | (share > 0.9)) > 0.75


def test_the_coat_adds_its_thickness():
    h, r = bumps(), rub(amount=0.0, thick=0.2)
    assert np.mean(r["height"] - h) == pytest.approx(0.2, abs=0.01) and r["height"].std() < h.std()
    gone = rub(amount=1.0, thick=0.2)
    assert np.allclose(gone["height"], h)
