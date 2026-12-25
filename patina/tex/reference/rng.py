"""numpy mirror of patina/tex/wgsl/rng.wgsl. Must stay bit-exact."""

from __future__ import annotations

import numpy as np

U32 = np.uint32


def lowbias32(v):
    x = np.asarray(v, dtype=U32).copy()
    with np.errstate(over="ignore"):
        x ^= x >> U32(16)
        x *= U32(0x7FEB352D)
        x ^= x >> U32(15)
        x *= U32(0x846CA68B)
        x ^= x >> U32(16)
    return x


def hash_seed(seed, node_seed):
    with np.errstate(over="ignore"):
        return lowbias32(U32(seed) ^ lowbias32(U32(node_seed) + U32(0x9E3779B9)))


def hash2(s, x, y):
    with np.errstate(over="ignore"):
        y = np.asarray(y, dtype=U32) * U32(0x85EBCA6B)
    return lowbias32(lowbias32(np.asarray(s, dtype=U32) ^ np.asarray(x, dtype=U32)) ^ y)


def hash3(s, x, y, z):
    with np.errstate(over="ignore"):
        z = np.asarray(z, dtype=U32) * U32(0xC2B2AE35)
    return lowbias32(hash2(s, x, y) ^ z)


def u01(h):
    return (np.asarray(h, dtype=U32) >> U32(8)).astype(np.float32) * np.float32(
        1.0 / 16777216.0
    )
