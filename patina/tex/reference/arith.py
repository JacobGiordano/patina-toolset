"""numpy references for the arithmetic nodes (add, sub, mul, div, min, max, neg, abs, clamp, pow).

All are polymorphic: inputs are widened to four channels with ``poly.fetch`` (Gray -> (v, v, v, 1)),
the operation runs on all four, and ``poly.store`` writes the output type (internals 2.5). One module
for the ten nodes because they share these few lines; each node has its own declaration and WGSL.
"""

from __future__ import annotations

import numpy as np

from patina.tex.reference.poly import fetch, store, type_of, widest

F32 = np.float32


def _binary(ctx, inputs, op):
    ta, tb = type_of(ctx, "a", inputs["a"]), type_of(ctx, "b", inputs["b"])
    a, b = fetch(inputs["a"], ta), fetch(inputs["b"], tb)
    to = ctx.type_of("out") if hasattr(ctx, "type_of") and ctx.type_of("out") else widest([ta, tb])
    with np.errstate(all="ignore"):
        return {"out": store(op(a, b).astype(F32), to)}


def _unary(ctx, inputs, op, name="x"):
    t = type_of(ctx, name, inputs[name])
    with np.errstate(all="ignore"):
        return {"out": store(op(fetch(inputs[name], t)).astype(F32), t)}


def safe_div(b):
    tiny = np.where(b < 0, F32(-1e-6), F32(1e-6)).astype(F32)
    return np.where(np.abs(b) < F32(1e-6), tiny, b).astype(F32)


def add(ctx, inputs, params):
    return _binary(ctx, inputs, lambda a, b: a + b)


def sub(ctx, inputs, params):
    return _binary(ctx, inputs, lambda a, b: a - b)


def mul(ctx, inputs, params):
    return _binary(ctx, inputs, lambda a, b: a * b)


def div(ctx, inputs, params):
    return _binary(ctx, inputs, lambda a, b: a / safe_div(b))


def min(ctx, inputs, params):  # noqa: A001 - the node's name
    return _binary(ctx, inputs, np.minimum)


def max(ctx, inputs, params):  # noqa: A001
    return _binary(ctx, inputs, np.maximum)


def neg(ctx, inputs, params):
    return _unary(ctx, inputs, lambda v: -v, name="a")


def abs(ctx, inputs, params):  # noqa: A001
    return _unary(ctx, inputs, np.abs)


def clamp(ctx, inputs, params):
    lo, hi = F32(params["lo"]), F32(params["hi"])
    return _unary(ctx, inputs, lambda v: np.minimum(np.maximum(v, lo), hi))


def clamp_range(params):
    lo, hi = params["lo"], params["hi"]
    return {"out": (lo if lo < hi else hi, hi)}


def pow_safe(v, e):
    e = F32(e)
    return np.where(v > 0, np.power(np.where(v > 0, v, F32(1)), e), F32(0)).astype(F32)


def pow(ctx, inputs, params):  # noqa: A001
    return _unary(ctx, inputs, lambda v: pow_safe(v, params["exponent"]))


def fract(ctx, inputs, params):
    return _unary(ctx, inputs, lambda v: (v - np.floor(v)).astype(F32))


def mod(ctx, inputs, params):
    m = F32(params["by"])
    return _unary(ctx, inputs, lambda v: (v - m * np.floor((v / m).astype(F32))).astype(F32))


def mod_range(params):
    return {"out": (0.0, float(params["by"]))}


def sin(ctx, inputs, params):
    return _unary(ctx, inputs, lambda v: np.sin(v).astype(F32))
