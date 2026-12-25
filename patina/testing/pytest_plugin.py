"""pytest plugin: fail a test on any record from the ``wgpu`` logger.

Load it from conftest.py with ``pytest_plugins = ["patina.testing.pytest_plugin"]``.

- Every test call runs inside a WgpuLogCollector (WARNING and above). If wgpu
  logged anything, the test fails with the messages, even if its asserts passed.
- The collector resets wgpu-py's per-message de-duplication counter first,
  so an error seen in an earlier test is not hidden in a later one.
- Opt out per test with ``@pytest.mark.allow_wgpu_log`` (for tests that
  provoke a log on purpose and check it themselves).
- Fixtures ``gpu_adapter`` and ``gpu_device`` (session scope) open the device
  named by PATINA_DEVICE; the test default is ``cpu`` (lavapipe), the test
  device of record.
"""

from __future__ import annotations

import os

import pytest

from patina.core.wgpu_errors import WgpuLogCollector


def pytest_configure(config):
    # Import wgpu once, up front. It asserts that the "wgpu" logger is its own
    # Logger subclass; if the module is imported later inside a test that uses
    # `pytester` (which restores sys.modules afterwards), the next import in that
    # process finds the old logger and fails. Seen with pytest-xdist workers.
    import wgpu  # noqa: F401

    # Configure the wgpu instance for the session's device before any test runs. The Vulkan driver
    # filter (lavapipe only for "cpu") is process-wide and fixed by the first device request, so a
    # test that asks for "cpu" first (monkeypatched PATINA_DEVICE, `--device cpu`) would otherwise
    # hide the GPU from every later test in the same xdist worker during a GPU run.
    from patina.core.device import _configure_instance

    _configure_instance(os.environ.get("PATINA_DEVICE", "cpu").strip().lower() or "cpu")

    config.addinivalue_line(
        "markers", "allow_wgpu_log: do not fail this test on wgpu log records"
    )


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    if item.get_closest_marker("allow_wgpu_log"):
        return (yield)
    with WgpuLogCollector() as logs:
        result = yield
    if logs.records:
        pytest.fail("wgpu logged during the test:\n" + "\n---\n".join(logs.messages()),
                    pytrace=False)
    return result


@pytest.fixture(scope="session")
def gpu_spec():
    return os.environ.get("PATINA_DEVICE", "cpu").strip().lower() or "cpu"


@pytest.fixture(scope="session")
def gpu_adapter(gpu_spec):
    from patina.core.device import select_adapter

    return select_adapter(gpu_spec)


@pytest.fixture(scope="session")
def gpu_device(gpu_adapter):
    from patina.core.device import create_device

    with WgpuLogCollector() as logs:
        dev = create_device(gpu_adapter)
    logs.raise_if_any()
    return dev
