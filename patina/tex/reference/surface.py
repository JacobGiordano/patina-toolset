"""numpy mirror of lib/surface.wgsl: several texels of a surface as one, for smaller mip levels and supersampled renders. What is
averaged how, and why, is said there."""

from __future__ import annotations

import numpy as np

F0, EPS = 0.04, 1e-3
LUMA = np.array([0.2126, 0.7152, 0.0722])


def box_down(a: np.ndarray, k: int = 2) -> np.ndarray:
    """Mean over k x k texels (a side shorter than k collapses to one)."""
    h, w = a.shape[:2]
    h2, w2 = max(1, h // k), max(1, w // k)
    return a.reshape(h2, h // h2, w2, w // w2, *a.shape[2:]).mean(axis=(1, 3))


def surface_sum(albedo, opacity, normal, roughness, metallic) -> np.ndarray:
    """(h, w, 12) float64: the three vec4 of SurfaceSum side by side."""
    albedo, normal = np.asarray(albedo, np.float64)[..., :3], np.asarray(normal, np.float64)[..., :3]
    o = np.clip(np.asarray(opacity, np.float64), 0, 1) + EPS
    m = np.clip(np.asarray(metallic, np.float64), 0, 1) * (albedo @ LUMA + EPS)
    w = o * (F0 + m)
    r = np.asarray(roughness, np.float64)
    return np.concatenate([albedo * o[..., None], o[..., None], normal * o[..., None], (m * o)[..., None], normal * w[..., None], (r * w)[..., None]], -1)


def surface_maps(s: np.ndarray) -> dict:
    """{albedo (h, w, 3), opacity, normal (h, w, 3), roughness, metallic} of mean sums."""
    o = s[..., 3]
    w = F0 * o + s[..., 7]
    ln = np.linalg.norm(s[..., 4:7], axis=-1, keepdims=True)
    rough = np.clip(s[..., 11] / w, 0, 1)
    n = s[..., 8:11] / w[..., None]
    lost = np.clip(1 - (n * n).sum(-1), 0, 1)
    a = rough * rough
    return {"albedo": s[..., :3] / o[..., None], "opacity": np.clip(o - EPS, 0, 1),
            "normal": np.where(ln > 1e-12, s[..., 4:7] / np.maximum(ln, 1e-12), [0.0, 0.0, 1.0]),
            "roughness": np.where(lost > 1e-6, np.clip(a * a + (1 - a) * lost, 0, 1) ** 0.25, rough),
            "metallic": np.clip(s[..., 7] / (s[..., :3] @ LUMA + EPS * o), 0, 1)}


def shrink(maps: dict, k: int = 2) -> dict:
    """The maps of a surface (albedo, normal, roughness, metallic, opacity if any) at 1/k of the size."""
    h, w = maps["roughness"].shape
    op = maps.get("opacity")
    return surface_maps(box_down(surface_sum(maps["albedo"], np.ones((h, w)) if op is None else op, maps["normal"], maps["roughness"],
                                             maps["metallic"]), k))


# --------------------------------------------------------------------------- the shrink nodes (patina/tex/nodes/shrink_internal.py)


def node_shrink(ctx, inputs, params):
    return {"out": box_down(np.asarray(inputs["x"], np.float64), params["factor"]).astype(np.float32)}


def node_shrink_normal(ctx, inputs, params):
    a = box_down(np.asarray(inputs["x"], np.float64)[..., :3], params["factor"])
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    a = np.where(n > 1e-12, a / np.maximum(n, 1e-12), [0.0, 0.0, 1.0])
    return {"out": np.concatenate([a, np.zeros_like(n)], -1).astype(np.float32)}


def node_shrink_id(ctx, inputs, params):
    a, k = np.asarray(inputs["x"]), params["factor"]
    h, w = a.shape[0] // k, a.shape[1] // k
    b = a.reshape(h, k, w, k).swapaxes(1, 2).reshape(h, w, k * k)
    n = (b[..., None] == b[..., None, :]).sum(-1)
    return {"out": np.take_along_axis(b, n.argmax(-1)[..., None], -1)[..., 0].astype(np.uint32)}


def node_shrink_surface(ctx, inputs, params):
    m = shrink(inputs, params["factor"])
    h, w = m["roughness"].shape
    out = {c: np.asarray(m[c], np.float32) for c in ("opacity", "roughness", "metallic")}
    out["albedo"] = np.concatenate([m["albedo"], np.ones((h, w, 1))], -1).astype(np.float32)
    out["normal"] = np.concatenate([m["normal"], np.zeros((h, w, 1))], -1).astype(np.float32)
    return out
