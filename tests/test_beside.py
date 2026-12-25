"""patina/preview/beside.py: the lit picture of `patina compare` (one low light from the upper left, with cast shadows)."""

import numpy as np

from patina.preview.beside import light

N = 128


def flat(height, **more):
    a = np.full((N, N, 3), 0.2, np.float32)
    up = np.zeros((N, N, 3), np.float32)
    up[..., 2] = 1
    one = np.ones((N, N), np.float32)
    return light(a, up, 0.8 * one, 0 * one, height.astype(np.float32), **more)


def test_a_flat_surface_is_lit_evenly_and_keeps_its_colour():
    lit, plain = flat(np.zeros((N, N)))
    assert np.ptp(lit) == 0 and 100 < lit[0, 0, 0] < 150
    assert (plain == 124).all()                                     # 0.2 linear


def test_a_block_throws_its_shadow_down_to_the_right_only():
    h = np.zeros((N, N))
    h[40:60, 40:60] = 8
    lit, plain = flat(h)
    lit = lit[..., 0].astype(int)
    assert lit[62, 62] < 0.75 * lit[10, 10]                         # just beside it, away from the light
    assert lit[37, 37] == lit[10, 10] == lit[50, 50]                # towards the light, and on top
    assert lit[90, 90] == lit[10, 10]                               # a shadow ends
    assert (plain == plain[0, 0]).all()


def test_a_shadow_goes_over_the_border():
    h = np.zeros((N, N))
    h[-6:, -6:] = 8
    lit, _ = flat(h)
    assert lit[2, 2, 0] < 0.75 * lit[64, 64, 0]


def test_holes_are_grey():
    lit, _ = flat(np.zeros((N, N)), opacity=np.zeros((N, N), np.float32))
    assert (lit == lit[0, 0]).all() and abs(int(lit[0, 0, 0]) - 111) <= 1      # 0.16 linear
