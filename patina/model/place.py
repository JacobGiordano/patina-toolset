"""Where a part of a model stands: .scale, .rotate, .at in this order, then .array, .radial and .mirror in the order they are written. The same rules
as for meshes (patina/mesh/blender_worker)."""

from __future__ import annotations

import math

import numpy as np


def _turn(deg: float) -> tuple[float, float]:
    q = deg / 90.0
    return [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][int(q) % 4] if q == int(q) else (math.cos(math.radians(deg)), math.sin(math.radians(deg)))


def rotation(axis: str, deg: float) -> np.ndarray:
    c, s = _turn(deg)
    i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    M = np.eye(4)
    M[i, i], M[i, j], M[j, i], M[j, j] = c, -s, s, c
    return M


def moved(v) -> np.ndarray:
    M = np.eye(4)
    M[:3, 3] = v
    return M


def about(M: np.ndarray, center) -> np.ndarray:
    c = np.asarray(center, float)
    return moved(c) @ M @ moved(-c)


def places(xf: dict, post: list) -> list[list[list[float]]]:
    """The matrices of a part and all its copies."""
    r = xf.get("rotate", (0, 0, 0))
    M = moved(xf.get("at", (0, 0, 0))) @ rotation("z", r[2]) @ rotation("y", r[1]) @ rotation("x", r[0]) @ np.diag([*xf.get("scale", (1, 1, 1)), 1.0])
    out = [M]
    for p in post:
        if p["op"] == "array":
            out = [moved(np.asarray(p["step"], float) * i) @ m for i in range(p["count"]) for m in out]
        elif p["op"] == "radial":
            out = [about(rotation(p["axis"], p["step"] * i), p["center"]) @ m for i in range(p["count"]) for m in out]
        else:
            for a in p["axes"]:
                flip = np.diag([-1.0 if a == b else 1.0 for b in "xyz"] + [1.0])
                out = out + [about(flip, p.get("center", (0, 0, 0))) @ m for m in out]
    return [m.tolist() for m in out]


__all__ = ["places"]
