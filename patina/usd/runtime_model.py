"""A numpy model of the parts of the Remix runtime that decide how an exported mesh and its normal map look.

Used by the offline mod check (tests/test_asset_export.py, ``scripts/validate_asset_mod.py``) in place of an
in-game test. Each function names the runtime code it mirrors (Remix Plus, ``dxvk-remix`` at 4a5fa055e46).
"""

from __future__ import annotations

import re

import numpy as np

UV_PRIMVARS = ("primvars:st", "primvars:uv", "primvars:st0", "primvars:st1", "primvars:st2", "primvars:UVMap")


def named_hash(name: str, prefix: str) -> int:
    """``getNamedHash`` (rtx_mod_usd.cpp): ``strtoull(name + len(prefix), nullptr, 16)`` when the name starts
    with the prefix, else 0. strtoull skips leading white space, takes an optional sign and ``0x``, and stops at
    the first character that is not a hex digit; no digits gives 0."""
    if not name.startswith(prefix):
        return 0
    m = re.match(r"\s*[+-]?(?:0[xX])?([0-9A-Fa-f]*)", name[len(prefix):])
    digits = m.group(1) if m else ""
    if not digits:
        return 0
    return int(digits, 16) & 0xFFFFFFFFFFFFFFFF if len(digits) <= 16 else 0xFFFFFFFFFFFFFFFF


def runtime_uv(st: np.ndarray) -> np.ndarray:
    """UsdMeshImporter::triangulate: texcoord.y = 1 - texcoord.y on load."""
    uv = np.array(st, np.float64, copy=True)
    uv[..., 1] = 1.0 - uv[..., 1]
    return uv


def runtime_triangles(face_vertex_indices: np.ndarray, orientation: str) -> np.ndarray:
    """UsdMeshUtil::ComputeTriangleIndices for an all-triangle mesh (``_FanTriangulate``): the runtime's own
    triangle is ``(i0, i2, i1)`` for ``rightHanded`` (``next = {2, 1}``) and ``(i0, i1, i2)`` for anything else
    (``flip`` swaps ``next``). Together with ``front_face`` this keeps a rightHanded counter-clockwise
    triangle front-facing: Remix holds it clockwise and marks clockwise as the front."""
    t = np.asarray(face_vertex_indices, np.int64).reshape(-1, 3)
    return t[:, [0, 2, 1]] if orientation == "rightHanded" else t


def octa_decode_hemisphere(rg: np.ndarray) -> np.ndarray:
    """unsignedOctahedralToHemisphereDirection (packing.slangh), strength 1: rg in 0..1."""
    p = np.asarray(rg, np.float64) * 2.0 - 1.0
    tx = (p[..., 0] + p[..., 1]) * 0.5
    ty = (p[..., 0] - p[..., 1]) * 0.5
    v = np.stack([tx, ty, 1.0 - np.abs(tx) - np.abs(ty)], axis=-1)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _orthogonalize(t: np.ndarray, n: np.ndarray) -> np.ndarray:
    return t - np.sum(t * n, axis=-1, keepdims=True) * n


def gen_tang_space(uvs: np.ndarray, pos: np.ndarray, normal: np.ndarray):
    """genTangSpace (math.slangh), vectorised over triangles: ``uvs`` (..., 3, 2) as the runtime holds them
    (after the v flip), ``pos`` (..., 3, 3), ``normal`` (..., 3) unit. Returns (T, B, degenerate mask); the
    degenerate fallback basis is not modelled (those rows are masked)."""
    uvs = np.asarray(uvs, np.float64)
    pos = np.asarray(pos, np.float64)
    n = np.asarray(normal, np.float64)
    duv02 = uvs[..., 0, :] - uvs[..., 2, :]
    duv12 = uvs[..., 1, :] - uvs[..., 2, :]
    dp02 = pos[..., 0, :] - pos[..., 2, :]
    dp12 = pos[..., 1, :] - pos[..., 2, :]
    det = duv02[..., 0] * duv12[..., 1] - duv02[..., 1] * duv12[..., 0]
    bad = np.abs(det) < 1e-8
    inv = np.where(bad, 0.0, 1.0 / np.where(bad, 1.0, det))[..., None]
    raw_t = (duv12[..., 1:2] * dp02 - duv02[..., 1:2] * dp12) * inv
    raw_b = (-duv12[..., 0:1] * dp02 + duv02[..., 0:1] * dp12) * inv
    new_t = _orthogonalize(raw_t, n)
    new_b = np.cross(n, new_t)
    bad |= np.all(np.cross(raw_t, raw_b) == 0, axis=-1) | np.all(new_t == 0, axis=-1) | np.all(new_b == 0, axis=-1)
    sign = np.where(np.sum(new_b * raw_b, axis=-1) < 0, -1.0, 1.0)[..., None]
    T = new_t / np.maximum(np.linalg.norm(new_t, axis=-1, keepdims=True), 1e-30)
    B = sign * new_b / np.maximum(np.linalg.norm(new_b, axis=-1, keepdims=True), 1e-30)
    return T, B, bad


def shade_normal(T: np.ndarray, B: np.ndarray, N: np.ndarray, n_ts: np.ndarray) -> np.ndarray:
    """opaque_surface_material_interaction.slangh: normal = normalize(tangentToWorld * tangentNormal), where
    worldToTangent has rows T, B, N, so the result is T*x + B*y + N*z."""
    w = T * n_ts[..., 0:1] + B * n_ts[..., 1:2] + N * n_ts[..., 2:3]
    return w / np.linalg.norm(w, axis=-1, keepdims=True)


def front_face(orientation: str) -> str:
    """rtx_mod_usd.cpp processMesh: frontFace = CLOCKWISE when rightHanded, else COUNTER_CLOCKWISE (Remix's
    own convention, applied together with the index order above)."""
    return "clockwise" if orientation == "rightHanded" else "counter_clockwise"


__all__ = ["named_hash", "runtime_uv", "runtime_triangles", "octa_decode_hemisphere", "gen_tang_space",
           "shade_normal", "front_face", "UV_PRIMVARS"]
