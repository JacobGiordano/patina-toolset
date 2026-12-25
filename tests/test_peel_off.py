"""peel_off: what the generated node checks cannot see: how much comes off, torn and crisp borders, and every unit on its own."""

from types import SimpleNamespace

import numpy as np
import pytest

from patina.tex.reference.peel_off import peel_off

BASE = dict(amount=0.3, size=0.06, rough=0.6, edges=0.5, curl=0.5, stretch=1.0, direction="x", seed=3)
N = 256


def run(inputs=None, n=N, **kw):
    p = {**BASE, **kw}
    return peel_off(SimpleNamespace(size=(n, n), seed=np.uint32(1)), inputs or {}, {**p, "size": p["size"] * n})


def boxes(n=N, k=4):
    """k x k raised blocks with a groove between them: (height, id)."""
    y, x = np.mgrid[0:n, 0:n]
    c = n // k
    d = np.minimum(np.minimum(x % c, c - 1 - x % c), np.minimum(y % c, c - 1 - y % c))
    return np.clip((d - 3) / 4, 0, 1).astype(np.float32), (y // c * k + x // c + 1).astype(np.uint32)


@pytest.mark.parametrize("amount", [0.0, 0.1, 0.3, 0.7, 1.0])
@pytest.mark.parametrize("on_blocks", [False, True])
def test_amount_is_the_share_that_is_gone(amount, on_blocks):
    h, ident = boxes()
    got = run({"height": h, "id": ident} if on_blocks else None, amount=amount)["gone"].mean()
    assert got == pytest.approx(amount, abs=0.02)


def test_the_border_is_crisp():
    """Skin or no skin: hardly any texel lies between, on a slow field as on a rough one."""
    for rough in (0.0, 0.6):
        g = run(rough=rough, n=512)["gone"]
        assert ((g > 0.05) & (g < 0.95)).mean() < (0.03 if rough == 0 else 0.06)


def length_of_border(g):
    on = g > 0.5
    return (on != np.roll(on, 1, 0)).sum() + (on != np.roll(on, 1, 1)).sum()


def test_rough_tears_the_border():
    assert length_of_border(run(rough=1.0)["gone"]) > 2 * length_of_border(run(rough=0.0)["gone"])


def test_edges_lose_their_skin_first():
    h, ident = boxes()
    rim = (h > 0.6) & (np.minimum.reduce([np.roll(h, s, a) for s in (-6, 6) for a in (0, 1)]) < 0.5)
    top = (h > 0.99) & ~rim
    g = run({"height": h, "id": ident}, edges=1.5)["gone"]
    assert g[rim].mean() > 1.5 * g[top].mean()
    g = run({"height": h, "id": ident}, edges=0.0)["gone"]
    assert g[rim].mean() < 1.3 * g[top].mean()


def test_every_unit_peels_on_its_own():
    """Without id a patch runs over the joints; with id the two sides of a joint have nothing in common, and some units lose far more."""
    _, ident = boxes()
    g, one = run({"id": ident}, size=0.2)["gone"] > 0.5, run(size=0.2)["gone"] > 0.5
    joint = ident != np.roll(ident, 1, 1)
    jump = lambda m: (m != np.roll(m, 1, 1))[joint].mean()  # noqa: E731
    assert jump(g) > 4 * max(jump(one), 0.01)
    share = [g[ident == i].mean() for i in np.unique(ident)]
    assert max(share) > 0.5 and min(share) < 0.15


def test_profile_and_edge():
    r = run(curl=1.0)
    skin, bare = r["height"][r["gone"] == 0], r["height"][r["gone"] > 0.99]
    assert skin.min() >= 0.749 and skin.max() > 0.9 and bare.max() <= 0.301
    assert run(curl=0.0)["height"].max() <= 0.7501
    line = r["edge"] > 0.5
    near = np.zeros_like(line)
    on = r["gone"] > 0.5
    for a in (0, 1):
        near |= on != np.roll(on, 1, a)
    for _ in range(3):
        near = near | np.roll(near, 1, 0) | np.roll(near, -1, 0) | np.roll(near, 1, 1) | np.roll(near, -1, 1)
    assert near[line].mean() > 0.98                          # the edge lies on the border and nowhere else


def test_stretch_runs_along_direction():
    """The border of long flakes runs mostly along them."""
    def ratio(**kw):
        on = run(stretch=6.0, size=0.03, rough=0.3, **kw)["gone"] > 0.5
        return (on != np.roll(on, 1, 0)).sum() / (on != np.roll(on, 1, 1)).sum()
    assert ratio(direction="x") > 1.8 and ratio(direction="y") < 1 / 1.8


def test_density_says_where():
    """amount stays the share of the whole; it comes off where density is high and holds where it is 0; the border stays torn."""
    d = np.tile(np.clip((np.abs(np.arange(N) / N - 0.5) * 4 - 0.5), 0, 1).astype(np.float32), (N, 1))      # 1 at the sides, 0 in the middle
    g = run({"density": d}, amount=0.25)["gone"]
    assert g.mean() == pytest.approx(0.25, abs=0.02)
    assert g[d == 0].mean() < 0.001 and g[d == 1].mean() > 0.4
    assert g[(d > 0) & (d < 0.5)].mean() < 0.5 * g[d == 1].mean()
