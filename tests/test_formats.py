"""Storage and sampled texture rules patina depends on (docs/internals.md section 3)."""

import pytest

from patina.testing.probe import try_sampled, try_storage


@pytest.mark.parametrize("fmt", ["r32float", "r32uint", "rgba32float"])
def test_field_formats_write_only_storage(gpu_device, fmt):
    assert try_storage(gpu_device, fmt, "write-only") == "ok"


@pytest.mark.parametrize("fmt", ["r32float", "r32uint"])
def test_r32_read_write_is_core(gpu_device, fmt):
    assert try_storage(gpu_device, fmt, "read-write") == "ok"


def test_rgba32float_read_write_not_core(gpu_device):
    # Without texture-adapter-specific-format-features this must fail; patina
    # does not enable that feature, so colour nodes ping-pong.
    r = try_storage(gpu_device, "rgba32float", "read-write")
    assert r.startswith("raised GPUValidationError") and "ReadWrite" in r


@pytest.mark.parametrize(
    "fmt,stype",
    [("r32float", "unfilterable-float"), ("rgba32float", "unfilterable-float"), ("r32uint", "uint")],
)
def test_field_formats_texture_load(gpu_device, fmt, stype):
    assert try_sampled(gpu_device, fmt, stype, use_sampler=False) == "ok"


def test_float32_filtering_needs_feature(gpu_device):
    # patina does not request float32-filterable: hardware sampling of
    # r32float must be rejected, which keeps the manual-bilinear rule honest.
    assert "float32-filterable" not in gpu_device.features
    r = try_sampled(gpu_device, "r32float", "float", use_sampler=True)
    assert r.startswith("raised GPUValidationError")
