"""Percentiles from a sorted copy: the same numbers as ``np.percentile`` (method "linear"), faster.

``np.percentile`` copies its input and runs a multi-``kth`` partition on every call (about 1.5-2 ms
for a 512 x 512 field, and the same again for each further call on the same field). numpy's sort is
vectorised and takes about 0.5 ms for the whole field; after it, any percentile is an index lookup.
The result depends only on the order statistics at the two neighbouring indexes and on numpy's own
interpolation, which this module reuses step for step, so every number is bit-identical to
``np.percentile`` on the unsorted array (``tests/test_quantile.py`` compares them for float32 and
float64 fields, scalar and list ``q``, and the edge cases). Used by the sheet's statistics and the
render-time advice (W273), where the same field is asked for several percentiles.
"""

from __future__ import annotations

import numpy as np

try:  # numpy's own interpolation step, so the arithmetic (and its rounding) is the same
    from numpy.lib._function_base_impl import _lerp as _np_lerp
except ImportError:  # pragma: no cover - numpy moved it: fall back to np.percentile below
    _np_lerp = None


class Sorted:
    """One field's values, sorted once (``np.sort(a, axis=None)``); ``percentile`` as numpy's."""

    __slots__ = ("s", "dtype", "_fallback")

    def __init__(self, a: np.ndarray, dtype=None):
        """``dtype``: the percentiles of ``a.astype(dtype)`` (float64 for float32 values). A widening
        float conversion is exact and keeps the order, so the values are sorted in their own (faster)
        dtype and only the looked-up neighbours are converted."""
        a = np.asarray(a)
        dt = a.dtype if dtype is None else np.dtype(dtype)
        if dt != a.dtype and not (a.dtype.kind == "f" and dt.kind == "f" and dt.itemsize >= a.dtype.itemsize):
            a = a.astype(dt)                    # not a widening float conversion: convert first
        self.s = np.sort(a, axis=None)
        self.dtype = dt
        # NaN sorts last; numpy then returns NaN for every percentile: leave that to numpy itself
        self._fallback = _np_lerp is None or not self.s.size or (
            self.s.dtype.kind == "f" and bool(np.isnan(self.s[-1])))

    def percentile(self, q):
        """``np.percentile(a.astype(dtype), q)`` for the array this was made from, bit for bit."""
        if self._fallback:
            return np.percentile(self.s.astype(self.dtype), q)
        return percentile_of_sorted(self.s, q, self.dtype)


def percentile_of_sorted(s: np.ndarray, q, dtype=None):
    """``np.percentile(a, q)`` (method "linear", no NaN) given ``s = np.sort(a, axis=None)``; with
    ``dtype``, of ``a.astype(dtype)`` (a widening float conversion: the neighbours are converted).

    Mirrors ``numpy.lib._function_base_impl._quantile`` for a 1-D array: the virtual index
    ``(n - 1) * q / 100``, its floor and the next index (both clamped to the ends), gamma as the
    fractional part in the virtual index's dtype, and numpy's ``_lerp``. A python int or float ``q``
    uses weak promotion (gamma a python float), as ``np.percentile`` does."""
    weak_q = type(q) in (int, float)
    qq = np.true_divide(q, 100, out=...)
    n = s.shape[0]
    virtual = np.asanyarray((n - 1) * qq)
    prev = np.floor(virtual, out=...)
    nxt = np.add(prev, 1, out=...)
    above = virtual >= n - 1
    if above.any():
        prev[above] = -1
        nxt[above] = -1
    below = virtual < 0
    if below.any():
        prev[below] = 0
        nxt[below] = 0
    prev = prev.astype(np.intp)
    nxt = nxt.astype(np.intp)
    previous = s[prev]
    following = s[nxt]
    if dtype is not None and np.dtype(dtype) != s.dtype:
        previous = previous.astype(dtype)
        following = following.astype(dtype)
    gamma = np.asanyarray(virtual - prev)
    gamma = np.asanyarray(gamma, dtype=virtual.dtype)
    if weak_q:
        gamma = float(gamma)
    else:
        gamma = gamma.reshape(virtual.shape)
    return _np_lerp(previous, following, gamma)
