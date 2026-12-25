"""patina.core.quantile gives np.percentile's numbers bit for bit (sheet speed fix)."""

import numpy as np

from patina.core.quantile import Sorted, percentile_of_sorted

QS = [0, 1, 5, 25, 50, 75, 95, 99, 99.9, 100, 33.3, 0.01]


def _same(x, y):
    x, y = np.asarray(x), np.asarray(y)
    assert x.dtype == y.dtype and x.shape == y.shape
    assert x.tobytes() == y.tobytes()


def _arrays(rng):
    for n in (1, 2, 3, 7, 100, 1001, 512 * 512):
        for dt in (np.float32, np.float64):
            yield rng.standard_normal(n).astype(dt) * 3.0
            yield (rng.random(n) ** 3).astype(dt)
            yield np.round(rng.random(n) * 4).astype(dt)          # many ties
    x = np.linspace(0, 20, 256)
    yield (np.sin(x)[:, None] * np.cos(x)[None, :]).astype(np.float32)   # 2-D, smooth
    yield np.zeros((64, 64), np.float32)


def test_matches_numpy_percentile():
    rng = np.random.default_rng(7)
    for a in _arrays(rng):
        s = Sorted(a)
        for q in QS:
            _same(s.percentile(q), np.percentile(a, q))
            _same(s.percentile(float(q)), np.percentile(a, float(q)))
        _same(s.percentile([1, 50, 99]), np.percentile(a, [1, 50, 99]))
        _same(s.percentile([1, 99]), np.percentile(a, [1, 99]))
        _same(s.percentile([5, 50, 95, 99.9]), np.percentile(a, [5, 50, 95, 99.9]))
        _same(s.percentile(np.array([25.0, 75.0])), np.percentile(a, np.array([25.0, 75.0])))
        if a.size:
            assert float(s.s[0]) == float(a.min()) and float(s.s[-1]) == float(a.max())


def test_float_values_and_order_of_calls():
    """float() of each result (how the checks print them) and repeated queries."""
    rng = np.random.default_rng(3)
    a = rng.random((512, 512)).astype(np.float32).astype(np.float64)
    s = Sorted(a)
    for _ in range(2):
        assert [float(v) for v in s.percentile([1, 99])] == [float(np.percentile(a, 1)), float(np.percentile(a, 99))]
        assert float(s.percentile(1)) == float(np.percentile(a, 1))


def test_nan_falls_back_to_numpy():
    a = np.array([1.0, np.nan, 3.0], np.float32)
    s = Sorted(a)
    r = s.percentile([1, 50])
    assert np.isnan(r).all() and np.isnan(np.percentile(a, [1, 50])).all()


def test_direct_function():
    a = np.arange(10, dtype=np.float64)
    _same(percentile_of_sorted(np.sort(a), [10, 90]), np.percentile(a, [10, 90]))


def test_sorted_then_widened():
    """Sorting float32 values, then widening to float64, gives float64's percentiles."""
    rng = np.random.default_rng(11)
    for a in _arrays(rng):
        if a.dtype != np.float32:
            continue
        a64 = a.astype(np.float64)
        s = Sorted(a, np.float64)
        assert s.s.dtype == np.float32 and s.dtype == np.float64
        for q in QS:
            _same(s.percentile(q), np.percentile(a64, q))
        _same(s.percentile([1, 50, 99]), np.percentile(a64, [1, 50, 99]))
    ints = rng.integers(0, 9, 1000).astype(np.int32)       # not a float widening: converted first
    _same(Sorted(ints, np.float64).percentile([10, 90]), np.percentile(ints.astype(np.float64), [10, 90]))
