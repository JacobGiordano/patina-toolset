"""bricks: a brick wall, brick by brick. The shader and its numpy mirror agree on bricks large enough to show everything, in every bond."""

from __future__ import annotations

import numpy as np
import pytest

from patina.core.registry import get_registry
from patina.testing import properties as P

BONDS = ("running", "third", "flemish", "english", "stack", "common", "wild")
FULL = dict(count=(2, 6), variety=1.0, chips=0.9, torn=0.8, creased=0.7, pits=0.8, spots=0.9, spalled=0.4, worn=0.2, recess=0.4, hollow=0.5, smear=0.4, aged=0.6, seed=4)


def wall(n=256, gap=8):
    """Two bricks by four courses, every second course half a brick on, over the border of the tile."""
    y, x = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    c = 4 * y // n
    x = (x + c % 2 * n // 4) % n
    return np.where((y % (n // 4) >= gap) & (x % (n // 2) >= gap), 1 + 2 * c + 2 * x // n, 0).astype(np.uint32)


def both(gpu_device, ids=None, n=256, **kw):
    d = P.concrete(get_registry().lookup("bricks"))
    params, given = d.full_params(kw), {} if ids is None else {"id": ids}
    ctx = P._ctx((n, n), decl=d)
    return P.run_node(P.Evaluator(gpu_device), d, params, given, (n, n)), d.reference_fn()(ctx, given, d.kernel_values(params, ctx))


def agree(got, want):
    for o, v in want.items():
        if v.dtype == np.uint32:
            assert np.mean(got[o] != v) < 1e-3, o
        else:
            off = np.abs(got[o] - v)
            assert np.mean(off > 2e-3) < 2e-3, (o, float(off.max()), float(np.mean(off > 2e-3)))


@pytest.mark.parametrize("bond", BONDS)
def test_shader_and_reference_agree(bond, gpu_device):
    agree(*both(gpu_device, bond=bond, **FULL))


@pytest.mark.parametrize("kw", (dict(), dict(variety=1.0, smear=0.8, recess=0.0, chips=1.0)))
def test_shader_and_reference_agree_on_given_bricks(kw, gpu_device):
    agree(*both(gpu_device, wall(), size=0.25, joint=0.0, **kw))


def test_large_bricks_look_the_same_at_every_size(gpu_device):
    """Nothing is measured in texels: with bricks large enough to show the sand, a quarter of the size has the same shares of everything."""
    d, ev = P.concrete(get_registry().lookup("bricks")), P.Evaluator(gpu_device)
    params = d.full_params({**FULL, "smear": 0.2, "creased": 0.0})
    small, big = (P.run_node(ev, d, params, {}, (n, n)) for n in (512, 2048))
    for o, limit in dict(height=0.003, brick=0.02, tone=0.03, core=0.006, band=0.003, spots=0.045, holes=0.02, chip=0.015, film=0.02, mottle=0.03, speck=0.06).items():
        off = P.box_down(big[o], 4) - small[o]
        assert np.abs(off).mean() < limit and abs(off.mean()) < 0.008, (o, float(np.abs(off).mean()), float(off.mean()))
