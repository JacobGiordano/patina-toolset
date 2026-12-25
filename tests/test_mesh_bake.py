"""Cycles AO bake (patina/mesh/bake.py): analytic AO next to a wall, texel alignment with our raster,
determinism, the AO golden and its tolerance, the coverage fix-up and the cache.

Tolerances (docs/mesh-bake.md):
- One texel's AO is the mean of N cosine-weighted rays, each hit (0) or miss (1): its standard deviation is
  sqrt(p (1 - p) / N) <= 0.5 / sqrt(N). Means over a band of n texels have 0.5 / sqrt(n N) at most.
- Cycles on the CPU with a fixed seed is bit-identical across runs and thread counts on one machine (tested
  here); the golden still allows float noise from other CPUs: mean |diff| <= 1/255 over the occluded texels
  (golden AO < 0.98; unoccluded texels are exactly 1 whatever the noise) and the 99.9th percentile over all
  covered texels <= 0.02. Measured: the golden's own run differs by 1.5e-6 / 1.6e-4 (float16 storage); another
  noise pattern (seed 1) by 0.016 / 0.094, so it fails both by 4x.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from mesh_helpers import ROOT, blender_or_skip, cache_dir  # noqa: F401
from patina.mesh import bake, raster, uv
from patina.mesh.frozen import from_arrays
from patina.testing import mesh_samples

GOLDENS = ROOT / "tests" / "goldens" / "mesh_bake"
pytestmark = pytest.mark.usefixtures("cache_dir")


@pytest.fixture(scope="module")
def worker():
    blender_or_skip()
    from patina.mesh.client import Worker

    w = Worker()
    w.start()
    yield w
    w.close()
    assert not w.alive()


def _rot90(m):
    """The mesh turned 90 degrees about Z (x, y) -> (-y, x): the floor's gradient then runs along atlas rows."""
    a = dict(m.arrays())

    def rot(v):
        return np.stack([-v[..., 1], v[..., 0], v[..., 2]], -1).astype(np.float32)

    for k in ("position", "normal", "sharp_segments", "sharp_normals"):
        if k in a and a[k].size:
            a[k] = rot(a[k])
    return from_arrays(a, m.header)


def _floor_case(mesh, size, R, samples, worker, gpu_device):
    lay = uv.pack(mesh, size, padding=4)
    maps = raster.rasterize(lay.mesh, size, device=gpu_device)
    res = bake.bake_ao(lay.mesh, size, bake.AOSettings(samples=samples, seed=0, distance=R), maps=maps,
                       worker=worker, use_cache=False)
    return lay, maps, res


# ------------------------------------------------------------------ analytic


def test_ao_matches_the_infinite_wall(worker, gpu_device):
    """Floor next to a wall: AO = 1 - (acos s - s sqrt(1 - s^2)) / pi, s = x / R. Means over 1 cm bands of
    distance; at 256 samples and n >= 100 texels a band's noise is <= 0.5 / sqrt(25600) = 0.003."""
    R = 0.2
    _, maps, res = _floor_case(mesh_samples.floor_and_wall(), 256, R, 256, worker, gpu_device)
    cov = maps["coverage"] > 0
    floor = cov & (maps["normal_ws"][..., 2] > 0.5)
    x = maps["position"][..., 0][floor].astype(np.float64)
    v = res.ao[floor]
    exp = mesh_samples.wall_ao(x, R)
    bands = np.floor(x / 0.01).astype(int)
    checked = 0
    for b in np.unique(bands):
        s = bands == b
        if s.sum() < 100:
            continue
        assert abs(v[s].mean() - exp[s].mean()) < 0.006, (b, v[s].mean(), exp[s].mean())
        checked += 1
    assert checked >= 40
    assert abs(v[x > R + 0.01].mean() - 1.0) < 1e-6        # beyond the ray length nothing occludes
    assert res.ao[~cov].max() == 0


@pytest.mark.parametrize("turned", [False, True], ids=["columns", "rows"])
def test_bake_is_texel_aligned_with_the_raster(worker, gpu_device, turned):
    """Each baked texel belongs to the raster texel at the same (row, column): with a short ray length the
    AO gradient is steep, and shifting the bake by one texel along the gradient raises the error ~10x."""
    R = 0.03
    m = mesh_samples.floor_and_wall()
    if turned:
        m = _rot90(m)
    _, maps, res = _floor_case(m, 256, R, 256, worker, gpu_device)
    raw = res.raw
    pos = maps["position"].astype(np.float64)
    dist = pos[..., 1] if turned else pos[..., 0]
    floor = (maps["coverage"] > 0) & (maps["normal_ws"][..., 2] > 0.5)
    # which atlas axis the distance runs along
    step_rows = np.nanmean(np.abs(np.diff(np.where(floor, dist, np.nan), axis=0)))
    step_cols = np.nanmean(np.abs(np.diff(np.where(floor, dist, np.nan), axis=1)))
    axis = 0 if step_rows > step_cols else 1

    def rms(shift):
        r2 = np.roll(raw, shift, axis)
        sel = floor & (r2 >= 0) & (dist > 0.001) & (dist < 1.2 * R)
        e = r2[sel] - mesh_samples.wall_ao(dist[sel], R)
        return float(np.sqrt((e ** 2).mean()))

    e0, em, ep = rms(0), rms(-1), rms(1)
    assert e0 < 0.012 and em > 4 * e0 and ep > 4 * e0, (e0, em, ep)


def test_deterministic_across_runs_and_threads(worker, gpu_device):
    lay = uv.pack(mesh_samples.floor_and_wall(), 128, padding=4)
    s = bake.AOSettings(samples=32, seed=0, distance=0.2)
    a = bake.bake_ao_raw(lay.mesh, 128, s, worker=worker, threads=0)
    b = bake.bake_ao_raw(lay.mesh, 128, s, worker=worker, threads=1)
    c = bake.bake_ao_raw(lay.mesh, 128, s, worker=worker, threads=0)
    assert a.dtype == np.float32 and a.shape == (128, 128)
    assert np.array_equal(a, b) and np.array_equal(a, c)
    d = bake.bake_ao_raw(lay.mesh, 128, bake.AOSettings(samples=32, seed=1, distance=0.2), worker=worker)
    assert not np.array_equal(a, d)


# ------------------------------------------------------------------ golden


def test_ao_golden(worker, gpu_device):
    golden = json.loads((GOLDENS / "ao_scene.json").read_text())
    want = np.load(GOLDENS / "ao_scene.npy").astype(np.float32)
    rec, st = mesh_samples.ao_golden_record(worker=worker)
    for k in ("size", "settings", "packed_mesh_sha256", "covered_texels", "blender"):
        assert rec[k] == golden[k], k
    cov = st.maps["coverage"] > 0
    got = st.ao.ao
    occ = cov & (want < 0.98)
    assert occ.sum() > 5000                   # the scene has real occlusion to compare
    diff = np.abs(got - want)
    assert diff[occ].mean() <= 1 / 255 and np.percentile(diff[cov], 99.9) <= 0.02, \
        (diff[occ].mean(), np.percentile(diff[cov], 99.9))
    assert np.all(got[~cov] == 0) and got[cov].min() >= 0 and got[cov].max() <= 1
    # the tolerance has teeth: another noise pattern fails it
    _, st1 = mesh_samples.ao_golden_record(worker=worker, seed=1)
    d1 = np.abs(st1.ao.ao - want)
    assert d1[occ].mean() > 2 / 255 and np.percentile(d1[cov], 99.9) > 0.04


# ------------------------------------------------------------------ fix-up and cache


def test_fill_unbaked():
    cov = np.zeros((6, 6), np.float32)
    cov[1:5, 1:5] = 1
    isl = np.zeros((6, 6), np.uint32)
    isl[1:5, 1:3] = 1
    isl[1:5, 3:5] = 2
    raw = np.full((6, 6), bake.UNBAKED, np.float32)
    raw[2:5, 1:3] = 0.25                     # island 1 baked except its top row
    raw[1:5, 3:5] = 0.75                     # island 2 fully baked
    raw[5, 1] = 0.5                          # baked by Cycles, gutter to us
    ao, filled, dropped = bake.fill_unbaked(raw, cov, isl)
    assert filled == 2 and dropped == 1
    assert np.all(ao[1, 1:3] == 0.25)        # from island 1 only, never from island 2's 0.75 next door
    assert np.all(ao[1:5, 3:5] == 0.75) and ao[5, 1] == 0 and ao[0].max() == 0
    # an island Cycles missed entirely takes 1 (unoccluded) rather than a neighbour's value
    raw2 = raw.copy()
    raw2[1:5, 1:3] = bake.UNBAKED
    ao2, filled2, _ = bake.fill_unbaked(raw2, cov, isl)
    assert filled2 == 8 and np.all(ao2[1:5, 1:3] == 1.0)


def test_cache_hit_does_not_start_blender(worker, gpu_device, monkeypatch):
    lay = uv.pack(mesh_samples.floor_and_wall(), 64, padding=2)
    maps = raster.rasterize(lay.mesh, 64, device=gpu_device)
    s = bake.AOSettings(samples=8, seed=0, distance=0.2)
    first = bake.bake_ao(lay.mesh, 64, s, maps=maps, worker=worker)
    assert not first.cached and first.key

    def boom(*a, **k):
        raise AssertionError("the bake ran again")

    monkeypatch.setattr(bake, "bake_ao_raw", boom)
    second = bake.bake_ao(lay.mesh, 64, s, maps=maps, worker=worker)
    assert second.cached and second.key == first.key and np.array_equal(second.ao, first.ao)
    with pytest.raises(AssertionError, match="ran again"):        # other settings, other key
        bake.bake_ao(lay.mesh, 64, bake.AOSettings(samples=9, seed=0, distance=0.2), maps=maps, worker=worker)


def test_bake_needs_uvs_and_matching_maps(gpu_device):
    m = mesh_samples.floor_and_wall()
    with pytest.raises(ValueError, match="packed"):
        bake.bake_ao_raw(m, 64)
    lay = uv.pack(m, 64, padding=2)
    maps = raster.rasterize(lay.mesh, 64, device=gpu_device)
    with pytest.raises(ValueError, match="64 px"):
        bake.bake_ao(lay.mesh, 128, maps=maps)


def test_worker_rejects_bad_bake_args(worker):
    from patina.mesh.client import WorkerError

    lay = uv.pack(mesh_samples.floor_and_wall(), 64, padding=2)
    for bad in (bake.AOSettings(samples=0), bake.AOSettings(distance=-1.0)):
        with pytest.raises(WorkerError):
            bake.bake_ao_raw(lay.mesh, 64, bad, worker=worker)
    with pytest.raises(WorkerError):
        bake.bake_ao_raw(lay.mesh, 8, worker=worker)
    assert worker.alive()
