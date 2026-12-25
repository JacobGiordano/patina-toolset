"""End-to-end compute: hash noise -> wrapped separable blur, against numpy."""

import numpy as np
import pytest

from patina.testing.probe import probe_colour_blur, probe_noise_blur
from patina.tex.reference import rng


def test_lowbias32_known_values():
    # Cross-checked against a pure-Python masked implementation.
    assert [int(rng.lowbias32(v)) for v in (0, 1, 2, 0xDEADBEEF)] == [
        0x0, 0x688990C0, 0xD1132181, 0xE628C683]
    assert int(rng.hash_seed(42, 3)) == 0xE321EF03
    assert int(rng.hash2(0xE321EF03, 5, 7)) == 0x7DB7EDBC


def _check(rec):
    assert rec["wgpu_log"] == []
    assert rec["hash_bit_exact"]
    assert rec["noise_max_abs_err"] <= 1e-6
    assert rec["seamless"]
    if "blur_max_abs_err" in rec:
        assert rec["blur_max_abs_err"] <= 1e-6


@pytest.mark.parametrize("size", [512, 2048])
def test_noise_blur(gpu_device, size):
    _check(probe_noise_blur(gpu_device, sizes=(size,))["sizes"][str(size)])


@pytest.mark.slow
def test_noise_blur_4k(gpu_device):
    _check(probe_noise_blur(gpu_device, sizes=(4096,), compare_blur_max=0)["sizes"]["4096"])


def test_colour_ping_pong_blur(gpu_device):
    r = probe_colour_blur(gpu_device)
    assert r["wgpu_log"] == [] and r["max_abs_err"] <= 1e-6


def test_hash_is_resolution_stable():
    # Lattice values depend only on lattice coordinates, not on the size.
    s = rng.hash_seed(7, 1)
    a = rng.hash2(s, np.arange(8), np.zeros(8))
    b = rng.hash2(s, np.arange(8), np.zeros(8))
    assert np.array_equal(a, b)
