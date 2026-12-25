"""Shared helpers for the mesh tests: UV pack and raster, and the Blender worker (real pinned Blender)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from patina.mesh.client import WorkerError, find_blender

ROOT = Path(__file__).resolve().parent.parent

# The Blender worker's sample frozen mesh.
# PATINA_WORKER_SAMPLE points at another copy (for a check before the merge).
WORKER_SAMPLE = Path(os.environ.get("PATINA_WORKER_SAMPLE")
                     or ROOT / "tests" / "data" / "frozen_sample_box2.npz")


def worker_sample():
    from patina.mesh import frozen

    if not WORKER_SAMPLE.exists():
        pytest.skip(f"{WORKER_SAMPLE} not present (comes with the Blender worker branch)")
    return frozen.load(WORKER_SAMPLE)


def is_lavapipe(adapter) -> bool:
    return adapter.adapter_type == "CPU"


def gap_between_islands(island: np.ndarray, max_d: int = 40) -> int:
    """Smallest Chebyshev distance between texel centres of two different islands (max_d + 1 if none)."""
    H, W = island.shape
    for d in range(1, max_d + 1):
        for dy in range(-d, d + 1):
            for dx in range(-d, d + 1):
                if max(abs(dx), abs(dy)) != d:
                    continue
                a = island[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)]
                b = island[max(0, -dy):H + min(0, -dy), max(0, -dx):W + min(0, -dx)]
                if np.any((a > 0) & (b > 0) & (a != b)):
                    return d
    return max_d + 1


def edge_neighbours(mesh):
    """Pairs of triangles that share an edge by position: list of (t1, t2, edge key)."""
    q = np.round(mesh.position.astype(np.float64) * 1e5).astype(np.int64)
    edges: dict = {}
    for t, tri in enumerate(mesh.triangles):
        for u, v in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            ku, kv = tuple(q[u]), tuple(q[v])
            edges.setdefault((min(ku, kv), max(ku, kv)), []).append(t)
    return [(ts[0], ts[1], k) for k, ts in edges.items() if len(ts) == 2]


def sharp_keys(mesh):
    s = np.round(mesh.sharp_segments.astype(np.float64).reshape(-1, 2, 3) * 1e5).astype(np.int64)
    return {(min(tuple(a), tuple(b)), max(tuple(a), tuple(b))) for a, b in s}

ASSETS = Path(__file__).resolve().parent / "recipes_assets"


def blender_or_skip():
    if not os.environ.get("XDG_RUNTIME_DIR"):
        pytest.skip("XDG_RUNTIME_DIR is not set")
    try:
        return find_blender()
    except WorkerError:
        pytest.skip("the pinned Blender is not installed (scripts/fetch_toolchain.sh blender)")


@pytest.fixture(scope="module")
def cache_dir():
    """A private cache root inside the repository, removed after the module."""
    d = ROOT / "out" / f"pytest-mesh-{os.getpid()}-{os.urandom(3).hex()}"
    old = os.environ.get("PATINA_CACHE_DIR")
    os.environ["PATINA_CACHE_DIR"] = str(d)
    yield d
    if old is None:
        os.environ.pop("PATINA_CACHE_DIR", None)
    else:
        os.environ["PATINA_CACHE_DIR"] = old
    shutil.rmtree(d, ignore_errors=True)


def geometry_checks(b, closed=True):
    """Invariants every build must meet: dtypes, unit normals, outward CCW winding, ids in range."""
    a = b.arrays
    p, n, t = a["position"], a["normal"], a["triangles"]
    assert p.dtype == np.float32 and n.dtype == np.float32 and t.dtype == np.uint32
    for k in ("tri_part", "tri_material", "sharp_convex", "sharp_part", "sharp_group"):
        assert a[k].dtype == np.uint32, k
    assert t.max() < len(p)
    assert np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-3)
    assert a["tri_part"].max() < len(b.parts) and a["tri_material"].max() < len(b.materials)
    pa, pb, pc = (p[t[:, i]].astype(np.float64) for i in range(3))
    gn = np.cross(pb - pa, pc - pa)
    agree = np.einsum("ij,ij->i", gn, n[t[:, 0]] + n[t[:, 1]] + n[t[:, 2]])
    assert np.all(agree > 0), "a triangle's winding disagrees with its corner normals"
    s = b.summary()
    if closed:
        assert s["manifold"], s
        assert s["volume_m3"] > 0, "inside out"
    assert s["degenerate_triangles"] == 0
    return s
