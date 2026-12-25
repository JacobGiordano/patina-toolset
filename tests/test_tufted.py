"""tufted: a padded cover held down by buttons."""

import numpy as np
import pytest

from tests.test_wear_kit import border_rank, ev, run  # noqa: F401  (ev is a fixture)

PLAIN = dict(count=(4, 4), pattern="square", uneven=0.0, wrinkle=0.0, pleat=0.0)


@pytest.mark.parametrize("params", [{}, dict(count=(1, 1), uneven=1.0, wrinkle=1.0), dict(count=(3, 5), uneven=1.0, seed=3), dict(count=(3, 3), pattern="square", cord=0.02, uneven=1.0)])
def test_it_runs_on_over_the_border(ev, params):  # noqa: F811
    out = run(ev, "tufted", **params)
    for name in ("height", "rub"):
        for axis in (0, 1):
            assert border_rank(out[name], axis) > 0.01, (name, axis)


def blobs(mask):
    """How many separate patches a mask has, over the borders."""
    left, n = mask.copy(), 0
    while left.any():
        n += 1
        grow = np.zeros_like(left)
        grow[tuple(np.argwhere(left)[0])] = True
        while True:
            more = grow.copy()
            for axis in (0, 1):
                more |= np.roll(grow, 1, axis) | np.roll(grow, -1, axis)
            more &= mask
            if (more == grow).all():
                break
            grow = more
        left &= ~grow
    return n


@pytest.mark.parametrize("pattern,count,want", [("diamond", (3, 4), 12), ("diamond", (2, 3), 8), ("square", (2, 3), 6)])
def test_as_many_buttons_as_asked_even_rows_in_a_diamond(ev, pattern, count, want):  # noqa: F811
    assert blobs(run(ev, "tufted", pattern=pattern, count=count, seed=1)["button"] > 0.5) == want


def test_the_relief_is_the_depth_between_top_and_button(ev):  # noqa: F811
    for size in (0.0, 0.05):
        h = run(ev, "tufted", **{**PLAIN, "button": size, "sunk": 0.5})["height"]
        n = h.shape[0]
        assert h.max() > 0.88 and h.min() < 0.17 and (h >= 1).mean() == 0
        assert h[n // 4 - 2:n // 4 + 2, n // 4 - 2:n // 4 + 2].mean() > 0.88                             # the middle between four buttons


def test_plump_padding_stands_up_closer_to_the_button(ev):  # noqa: F811
    slim, plump = (run(ev, "tufted", **{**PLAIN, "plump": p, "button": 0.03})["height"].mean() for p in (0.0, 1.0))
    assert slim > plump + 0.05                                                                            # a small dent leaves more of the seat flat


def test_tucks_and_creases_come_only_from_their_own_knobs(ev):  # noqa: F811
    base = dict(count=(3, 4), uneven=0.0, seed=2)
    flat = run(ev, "tufted", **base, pleat=0.0, wrinkle=0.0)["height"]
    tuck = flat - run(ev, "tufted", **base, pleat=1.0, wrinkle=0.0)["height"]
    fine = flat - run(ev, "tufted", **base, pleat=0.0, wrinkle=1.0)["height"]
    assert tuck.max() > 0.12 and fine.max() > 0.08
    assert (np.abs(tuck) > 0.02).mean() < 0.4 and (np.abs(fine) > 0.02).mean() < 0.4                      # folds, not a new shape


def test_a_cord_lies_between_the_buttons_and_is_not_cut_off(ev):  # noqa: F811
    out = run(ev, "tufted", **{**PLAIN, "count": (3, 3), "cord": 0.03})
    n = out["height"].shape[0]
    x = n // 3                                                                                            # half way between two buttons of a row
    line = out["cord"][:, x]
    assert abs((line > 0.5).sum() / n - 3 * 0.03) < 0.02
    top = out["height"][:, x][line > 0.5]
    assert top.max() < 1 and len(np.unique(top.round(4))) > 4                                              # round, not flat
    assert not run(ev, "tufted", **PLAIN)["cord"].any()


def across_a_cord(h, n, x, half):
    """The height beside the cord that runs along the row of buttons at n // 2, above and below it, at column x."""
    return h[n // 2 - half - 3:n // 2 - half, x].mean(), h[n // 2 + half:n // 2 + half + 3, x].mean()


def test_one_panel_lies_higher_beside_a_cord(ev):  # noqa: F811
    steps = []
    for seed in range(6):
        h = run(ev, "tufted", **{**PLAIN, "count": (3, 3), "cord": 0.03, "button": 0.05, "seed": seed})["height"]
        above, below = across_a_cord(h, h.shape[0], h.shape[0] // 3, round(0.035 * h.shape[0] / 2) + 1)
        steps.append(above - below)
    assert min(abs(s) for s in steps) > 0.03 and min(steps) < 0 < max(steps)                              # now one side, now the other


def test_a_cord_runs_in_thinner_under_a_button(ev):  # noqa: F811
    cord = run(ev, "tufted", **{**PLAIN, "count": (2, 2), "cord": 0.05, "button": 0.08})["cord"] > 0.5
    n = cord.shape[0]
    row = np.s_[n // 4 - n // 16:n // 4 + n // 16]                                                        # the row of buttons at 1/4, first button at 1/4
    middle, end = cord[row, n // 2].sum(), cord[row, n // 4 + round(0.052 * n)].sum()
    assert 0.5 * middle < end < 0.85 * middle


def test_without_a_cord_nothing_of_it_is_left(ev):  # noqa: F811
    a, b = (run(ev, "tufted", cord=c, uneven=0.0, wrinkle=0.0, pleat=0.0) for c in (0.0, 0.02))
    assert not a["cord"].any() and b["cord"].any()


def test_every_button_sits_and_is_covered_differently_when_uneven(ev):  # noqa: F811
    out = run(ev, "tufted", count=(3, 3), pattern="square", uneven=1.0, seed=5)
    on, deep = out["button"] > 0.5, []
    n = on.shape[0]
    for j in range(3):
        for i in range(3):
            cell = np.s_[j * n // 3:(j + 1) * n // 3, i * n // 3:(i + 1) * n // 3]
            deep.append(out["height"][cell][on[cell]].mean())
    assert np.std(deep) > 0.02
    assert np.abs(out["pull"][on]).max() > 0.05                                                           # the cover was cut separately and turned
    assert np.abs(run(ev, "tufted", **PLAIN)["pull"][run(ev, "tufted", **PLAIN)["button"] > 0.99]).max() < 1e-3


def test_the_pattern_is_drawn_towards_the_buttons(ev):  # noqa: F811
    pull = run(ev, "tufted", **PLAIN, button=0.0)["pull"]
    n = pull.shape[0]
    y, right, left = n // 8, n // 8 + n // 25, n // 8 - n // 25                                            # beside the first button at (1/8, 1/8)
    assert pull[y, right, 0] > 0.02 and pull[y, left, 0] < -0.02 and abs(pull[y, right, 1]) < 0.02
