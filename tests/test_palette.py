"""palette: what the generated node checks cannot see: shares, pieces, whole grains, and hue apart from brightness."""

from types import SimpleNamespace

import numpy as np
import pytest

from patina.preview.analyze import material_colors, palette_stops
from patina.tex.reference import palette as P

COLOURS = ((0.0, 0.20, 0.12, 0.08), (0.6, 0.10, 0.14, 0.16), (0.9, 0.30, 0.28, 0.20))
BASE = dict(colors=COLOURS, size=0.1, detail=0.9, grain=0.0045, speckle=0.25, blend=0.5, pieces=0.8, seed=0)


def render(n=256, id=None, **kw):
    p = {**BASE, **kw}
    return P.palette(SimpleNamespace(size=(n, n), seed=np.uint32(1)), {} if id is None else {"id": id}, {**p, "size": p["size"] * n, "grain": p["grain"] * n})


def squares(n=256, k=8):
    i = np.arange(n) * k // n
    return (i[:, None] * k + i[None] + 1).astype(np.uint32)


@pytest.mark.parametrize("kw", [dict(speckle=1.0), dict(speckle=0.0, blend=0.0), dict(speckle=0.0, blend=0.0, detail=0.0)])
def test_colours_cover_the_shares_asked_for(kw):
    got = np.mean([np.bincount(render(seed=s, **kw)["pick"].ravel(), minlength=4)[1:] / 256**2 for s in range(6)], 0)
    assert np.abs(got - [0.6, 0.3, 0.1]).max() < 0.06, got


def test_plain_colours_have_equal_shares():
    even = tuple((i / 3, *c[1:]) for i, c in enumerate((*COLOURS, (0, 0.4, 0.4, 0.4))))
    assert np.allclose(P.shares_of(even), 0.25)


def test_pieces_1_gives_one_colour_per_piece_and_pieces_differ():
    ids = squares()
    c = render(id=ids, pieces=1.0, speckle=0.0)["color"][..., :3]
    inside = np.stack([c[ids == i].std(0) for i in np.unique(ids)])
    means = np.stack([c[ids == i].mean(0) for i in np.unique(ids)])
    assert inside.max() < 1e-4 and means.std(0).max() > 0.02


def test_a_grain_is_one_colour_at_every_render_size():
    a, b = (render(n, grain=0.05, speckle=1.0)["color"][..., :3] for n in (128, 384))
    apart = np.abs(a - b.reshape(128, 3, 128, 3, 3).mean((1, 3))).max(-1)
    assert np.median(apart) < 2e-3 and (apart > 0.02).mean() < 0.25          # only texels on a border between grains differ


def test_hue_does_not_follow_brightness():
    c = render(colors=tuple((i / 4, *x) for i, x in enumerate(((0.2, 0.12, 0.08), (0.1, 0.14, 0.16), (0.3, 0.28, 0.2), (0.12, 0.08, 0.06), (0.25, 0.27, 0.28)))))["color"]
    warm, light = c[..., 0] / c[..., 2], c[..., :3].mean(-1)
    assert warm.std() > 0.15 and abs(np.corrcoef(warm.ravel(), light.ravel())[0, 1]) < 0.7


def test_photo_colours_are_told_apart_by_hue_not_by_brightness():
    r = np.random.default_rng(0)
    rust = r.random((128, 128)) < 0.3
    photo = np.where(rust[..., None], [0.55, 0.38, 0.27], [0.43, 0.42, 0.42]) * r.uniform(0.7, 1.3, (128, 128, 1))
    found = material_colors(photo, 2)
    red = [int(c["hex"][1:3], 16) / int(c["hex"][5:7], 16) for c in found]
    assert abs(found[0]["share_pct"] - 70) < 3 and red[0] < 1.1 and red[1] > 1.7, found
    assert palette_stops(found).startswith('[(0, "#') and palette_stops(found).count("#") == 2
