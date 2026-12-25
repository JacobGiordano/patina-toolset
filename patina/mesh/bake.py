"""Cycles AO bake on the frozen triangles and their xatlas UVs (docs/mesh-bake.md).

    from patina.mesh import bake
    ao = bake.bake_ao(layout.mesh, 512, maps=raster_maps)          # AOResult; ao.ao is float32 (512, 512)

The worker (``bake_ao`` op, internals 5.6) bakes with Cycles on the CPU device, a fixed seed and sample
count, bake margin 0, into a float image pre-filled with -1. Back here:

- **Coverage.** Our UV-space raster (``patina.mesh.raster``) decides which texels belong to the mesh (the
  top-left rule at texel centres). Cycles' own bake rasteriser disagrees on a few texels along island
  borders: a covered texel Cycles left at -1 is filled from its baked 8-neighbours of the same island
  (repeated rings), and a texel Cycles baked that our raster calls gutter is dropped. Gutter texels are 0,
  like every other map (the export fills the gutter).
- **Cache.** The raw bake (with its -1 texels) is stored in the disk cache of internals 7 under
  ``bake/<key>/ao.npy``; the key covers the packed mesh (geometry, UVs, ids), size, samples, seed,
  distance, the Blender version and the device. A hit does not start Blender.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import patina
from patina.core.diagnostics import Diagnostic
from patina.lang.ir import canonical, sha256_hex
from patina.mesh.client import Worker, cache_root, new_job_id
from patina.mesh.frozen import FrozenMesh

UNBAKED = -1.0
CACHE_VERSION = 1
FILL_RINGS = 8                 # neighbour rings tried before an island's mean is used


@dataclass(frozen=True)
class AOSettings:
    """Cycles AO settings. ``distance`` is the ray length in metres (occluders farther away do not count)."""

    samples: int = 128
    seed: int = 0
    distance: float = 0.2

    def record(self, size: int) -> dict:
        return {"map": "ao", "size": int(size), "samples": int(self.samples), "seed": int(self.seed),
                "distance": float(self.distance), "margin": 0}


@dataclass
class AOResult:
    ao: np.ndarray                         # float32 (size, size); 0 in the gutter
    raw: np.ndarray                        # as baked: -1 where Cycles wrote nothing
    size: int
    settings: AOSettings
    key: str | None = None
    cached: bool = False
    ms: float = 0.0
    filled: int = 0                        # covered texels Cycles did not bake (filled from neighbours)
    dropped: int = 0                       # texels Cycles baked that our raster calls gutter
    warnings: list[Diagnostic] = field(default_factory=list)

    def report(self) -> dict:
        return {"size": self.size, "samples": self.settings.samples, "seed": self.settings.seed,
                "distance_m": self.settings.distance, "cached": self.cached, "ms": round(self.ms, 1),
                "filled_texels": self.filled, "dropped_texels": self.dropped, "device": "cpu (Cycles)"}


# --------------------------------------------------------------------------- worker call


def bake_ao_raw(mesh: FrozenMesh, size: int, settings: AOSettings = AOSettings(), *,
                worker: Worker | None = None, threads: int = 0) -> np.ndarray:
    """One Cycles bake in the worker; returns the raw float32 (size, size) image (-1 = not baked)."""
    if mesh.uv is None:
        raise ValueError("bake_ao needs a packed mesh (patina.mesh.uv.pack)")
    own = worker is None
    w = worker or Worker()
    job = new_job_id("ao")
    try:
        if not w.alive():
            w.start()
        job_dir = w.jobs_root / job
        job_dir.mkdir(parents=True, exist_ok=False)
        for name, a in (("position", mesh.position), ("normal", mesh.normal), ("triangles", mesh.triangles),
                        ("uv", mesh.uv)):
            np.save(job_dir / f"{name}.npy", np.ascontiguousarray(a), allow_pickle=False)
        try:
            resp = w.call("bake_ao", {"size": int(size), "samples": int(settings.samples),
                                      "seed": int(settings.seed), "distance": float(settings.distance),
                                      "threads": int(threads)}, job=job)
            arrays = w.load_arrays(resp)
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)
    finally:
        if own:
            w.close()
    return arrays["ao"]


def fill_unbaked(raw: np.ndarray, coverage: np.ndarray, island: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Covered texels Cycles left unbaked take the mean of their baked 8-neighbours of the same island,
    ring by ring; any still left take their island's mean. Gutter becomes 0. Returns (ao, filled, dropped)."""
    cov = coverage > 0
    raw = np.asarray(raw, np.float32)
    baked = raw != UNBAKED
    dropped = int(np.count_nonzero(baked & ~cov))
    val = np.where(baked & cov, raw, 0.0).astype(np.float64)
    have = baked & cov
    need = cov & ~have
    filled = int(np.count_nonzero(need))
    H, W = raw.shape
    isl = np.asarray(island)
    for _ in range(FILL_RINGS):
        if not need.any():
            break
        acc = np.zeros((H, W))
        cnt = np.zeros((H, W))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                ys0, ys1 = max(0, dy), H + min(0, dy)
                xs0, xs1 = max(0, dx), W + min(0, dx)
                yd0, yd1 = max(0, -dy), H + min(0, -dy)
                xd0, xd1 = max(0, -dx), W + min(0, -dx)
                src_ok = have[ys0:ys1, xs0:xs1] & (isl[ys0:ys1, xs0:xs1] == isl[yd0:yd1, xd0:xd1])
                acc[yd0:yd1, xd0:xd1] += np.where(src_ok, val[ys0:ys1, xs0:xs1], 0.0)
                cnt[yd0:yd1, xd0:xd1] += src_ok
        newly = need & (cnt > 0)
        val[newly] = acc[newly] / cnt[newly]
        have = have | newly
        need = need & ~newly
    if need.any():
        for i in np.unique(isl[need]):
            sel = (isl == i) & have
            val[need & (isl == i)] = float(val[sel].mean()) if sel.any() else 1.0
    out = np.where(cov, val, 0.0).astype(np.float32)
    return out, filled, dropped


# --------------------------------------------------------------------------- cache (internals 7)


def ao_key(mesh: FrozenMesh, size: int, settings: AOSettings, blender_version: str) -> tuple[str, dict]:
    rec = {"cache": CACHE_VERSION, "kind": "bake", "subgraph": mesh.content_hash(),
           "settings": settings.record(size),
           "tool": {"blender": blender_version, "patina": patina.__version__}, "device": "cpu"}
    return sha256_hex(canonical(rec)), rec


def _cache_dir(key: str) -> Path:
    return cache_root() / f"v{CACHE_VERSION}" / "bake" / key[:2] / key


def cache_get(key: str, rec: dict) -> np.ndarray | None:
    d = _cache_dir(key)
    try:
        meta = json.loads((d / "meta.json").read_text())
        if meta.get("record") != json.loads(json.dumps(rec)):
            return None
        a = np.load(d / "ao.npy", allow_pickle=False)
    except (OSError, ValueError, KeyError):
        return None
    size = rec["settings"]["size"]
    if a.dtype != np.float32 or a.shape != (size, size):
        return None
    return a


def cache_put(key: str, rec: dict, raw: np.ndarray) -> bool:
    d = _cache_dir(key)
    if d.exists():
        return True
    tmp = d.with_name(d.name + f".tmp-{os.getpid()}")
    try:
        tmp.mkdir(parents=True, exist_ok=True)
        np.save(tmp / "ao.npy", np.ascontiguousarray(raw, np.float32), allow_pickle=False)
        (tmp / "meta.json").write_text(json.dumps({"record": rec, "created": time.time(),
                                                   "bytes": (tmp / "ao.npy").stat().st_size}, indent=1))
        os.replace(tmp, d)
        return True
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
        return d.exists()


# --------------------------------------------------------------------------- entry point


def bake_ao(mesh: FrozenMesh, size: int, settings: AOSettings = AOSettings(), *, maps=None,
            worker: Worker | None = None, use_cache: bool = True, threads: int = 0) -> AOResult:
    """AO of a packed mesh at ``size``. ``maps`` is the mesh's ``RasterMaps`` at the same size (rasterised
    here when not given). Raises ``WorkerError`` when the worker fails."""
    from patina.mesh.build import blender_version_string

    t0 = time.perf_counter()
    if maps is None:
        from patina.mesh import raster

        maps = raster.rasterize(mesh, size)
    if maps.size != size:
        raise ValueError(f"raster maps are {maps.size} px, the bake is {size} px")
    warnings: list[Diagnostic] = []
    key = rec = None
    raw = None
    if use_cache:
        try:
            key, rec = ao_key(mesh, size, settings, blender_version_string(worker.blender if worker else None))
        except OSError:
            key = None
        if key:
            raw = cache_get(key, rec)
    cached = raw is not None
    if raw is None:
        raw = bake_ao_raw(mesh, size, settings, worker=worker, threads=threads)
        if key and not cache_put(key, rec, raw):
            warnings.append(Diagnostic("W530", f"the disk cache at {cache_root()} is not writable; AO is baked "
                                               "again every time"))
    ao, filled, dropped = fill_unbaked(raw, maps["coverage"], maps["island_id"])
    return AOResult(ao=ao, raw=raw, size=size, settings=settings, key=key, cached=cached,
                    ms=(time.perf_counter() - t0) * 1000, filled=filled, dropped=dropped, warnings=warnings)


__all__ = ["AOSettings", "AOResult", "bake_ao", "bake_ao_raw", "fill_unbaked", "UNBAKED"]
