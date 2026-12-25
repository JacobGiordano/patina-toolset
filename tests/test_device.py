import os

import pytest

from patina.core.device import AdapterRecord, DeviceSelectionError, pick_adapter


def rec(i, device, typ, backend="Vulkan", vendor=""):
    return AdapterRecord(i, device, vendor, "", typ, backend, adapter=None)


MACHINE = [
    rec(0, "NVIDIA GeForce RTX 5080", "DiscreteGPU", vendor="nvidia"),
    rec(1, "llvmpipe (LLVM 23.1.5, 256 bits)", "CPU", vendor="llvmpipe"),
    rec(2, "llvmpipe (LLVM 23.1.5, 256 bits)", "CPU", backend="OpenGL"),
]


@pytest.mark.parametrize(
    "spec,index",
    [("cpu", 1), ("gpu", 0), ("", 0), ("5080", 0), ("NVIDIA", 0), ("llvmpipe", 1)],
)
def test_pick_rules(spec, index):
    assert pick_adapter(MACHINE, spec).index == index


def test_unset_falls_back_to_cpu():
    assert pick_adapter(MACHINE[1:], "").index == 1


def test_gpu_missing_is_an_error_listing_adapters():
    with pytest.raises(DeviceSelectionError, match="llvmpipe"):
        pick_adapter(MACHINE[1:], "gpu")


def test_opengl_adapter_never_picked():
    only_gl = [MACHINE[2], rec(3, "x", "CPU")]
    assert pick_adapter(only_gl, "cpu").index == 3


def test_selected_device_is_lavapipe_vulkan(gpu_adapter, gpu_spec):
    if gpu_spec != "cpu":
        pytest.skip("lavapipe-only check")
    assert gpu_adapter.adapter_type == "CPU"
    assert gpu_adapter.backend_type == "Vulkan"
    assert "llvmpipe" in gpu_adapter.device
    # cpu selection keeps the NVIDIA driver out of the process
    assert os.environ.get("VK_LOADER_DRIVERS_SELECT") == "*lvp*"


def test_requested_limits_reach_device(gpu_adapter, gpu_device):
    from patina.core.device import REQUESTED_LIMITS

    for k in REQUESTED_LIMITS:
        assert gpu_device.limits[k] == gpu_adapter.adapter.limits[k], k
    # patina needs more than the WebGPU default of 4 storage textures
    assert gpu_device.limits["max-storage-textures-per-shader-stage"] >= 8


RADV = rec(3, "AMD Ryzen 9 9950X3D (RADV RAPHAEL_MENDOCINO)", "IntegratedGPU", vendor="radv")


def test_gpu_prefers_discrete_then_integrated_never_lavapipe():
    assert pick_adapter([MACHINE[1], RADV, MACHINE[0]], "gpu").index == 0
    assert pick_adapter([MACHINE[1], RADV], "gpu").index == 3
    assert pick_adapter([MACHINE[1], RADV], "").index == 3
    with pytest.raises(DeviceSelectionError) as e:
        pick_adapter([MACHINE[1]], "gpu")
    assert e.value.code == "E503"


def test_named_adapter_missing_is_e503():
    with pytest.raises(DeviceSelectionError) as e:
        pick_adapter([MACHINE[1], RADV], "5080")
    assert e.value.code == "E503"


def test_unset_without_hardware_warns():
    r = rec(1, "llvmpipe", "CPU", vendor="llvmpipe")
    assert pick_adapter([r], "").index == 1
    assert [n["code"] for n in r.notes] == ["W512"]


def test_vram_guard_only_for_nvidia():
    from patina.core.device import vram_guard

    lvp = rec(1, "llvmpipe", "CPU", vendor="llvmpipe")
    nv = rec(0, "NVIDIA GeForce RTX 5080", "DiscreteGPU", vendor="nvidia")
    assert vram_guard(RADV, [RADV, lvp], free_mib=0) == (RADV, [])
    assert vram_guard(nv, [nv, lvp], free_mib=5000) == (nv, [])
    got, w = vram_guard(nv, [nv, lvp], free_mib=1000)
    assert got is lvp and w[0]["code"] == "W510"
    # unknown free VRAM: go ahead with W511 (monkeypatch the query)
    import patina.core.device as D

    orig = D.nvidia_free_mib
    D.nvidia_free_mib = lambda: None
    try:
        got, w = vram_guard(nv, [nv, lvp])
    finally:
        D.nvidia_free_mib = orig
    assert got is nv and w[0]["code"] == "W511"


def test_vram_guard_runs_for_a_named_nvidia_adapter(monkeypatch):
    import patina.core.device as D

    nv = rec(0, "NVIDIA GeForce RTX 5080", "DiscreteGPU", vendor="nvidia")
    lvp = rec(1, "llvmpipe", "CPU", vendor="llvmpipe")
    monkeypatch.setattr(D, "_DEFAULT", {})
    monkeypatch.setattr(D, "list_adapters", lambda spec=None: [nv, lvp])
    monkeypatch.setattr(D, "create_device", lambda r: f"device:{r.device}")
    monkeypatch.setattr(D, "nvidia_free_mib", lambda: 100)
    got, dev, warnings = D.default_device("5080")
    assert got is lvp and [w["code"] for w in warnings] == ["W510"]
