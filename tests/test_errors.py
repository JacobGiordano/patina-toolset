"""How wgpu-py 0.33 reports errors, and the fail-on-log hook."""

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from patina.testing.probe import probe_errors
from patina.core.wgpu_errors import WgpuLogCollector

ROOT = Path(__file__).resolve().parent.parent


def test_validation_errors_raise_not_log(gpu_device):
    res = probe_errors(gpu_device)
    for case in ("wgsl_syntax_error", "wgsl_type_error", "pipeline_layout_mismatch",
                 "bind_group_wrong_format", "dispatch_missing_bind_group",
                 "dispatch_over_limit", "queue_write_texture_out_of_bounds",
                 "storage_binding_over_limit"):
        assert res[case]["raised"] and res[case]["raised"].startswith("GPUValidationError"), case
        assert res[case]["logged"] == [], case


@pytest.mark.parametrize("case", ["submit_destroyed_texture", "submit_twice"])
def test_submit_validation_error_aborts_process(case, gpu_spec):
    """A validation error inside queue.submit is a Rust panic: SIGABRT, no exception."""
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    p = subprocess.run([sys.executable, str(ROOT / "tests" / "fatal_cases.py"), case, gpu_spec],
                       capture_output=True, text=True, env=env)
    assert p.returncode == -6
    assert "Error in wgpuQueueSubmit" in p.stderr


def test_destroy_after_submit_is_fine(gpu_spec):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    p = subprocess.run([sys.executable, str(ROOT / "tests" / "fatal_cases.py"),
                        "destroy_texture_after_submit", gpu_spec],
                       capture_output=True, text=True, env=env)
    assert p.returncode == 0 and "RESULT survived" in p.stdout


@pytest.mark.allow_wgpu_log
def test_wgpu_dedup_hides_repeats_unless_reset():
    from wgpu.backends.wgpu_native._api import error_handler

    msg = "patina dedup probe: same message"
    with WgpuLogCollector() as first:
        for _ in range(12):
            error_handler.log_error(msg)
    # 1 full + 8 shortened + 1 "hiding from now"; repeats 11 and 12 are dropped
    assert len(first.records) == 10
    assert first.records[-1].getMessage().endswith("(hiding from now)")
    # a new collector resets the counter, so the next test sees it again
    with WgpuLogCollector() as second:
        error_handler.log_error(msg)
    assert len(second.records) == 1


def test_hook_fails_test_on_wgpu_log(pytester):
    pytester.makeconftest('pytest_plugins = ["patina.testing.pytest_plugin"]')
    pytester.makepyfile(
        """
        import logging, pytest

        def test_logs():
            logging.getLogger("wgpu").error("device error from callback")

        def test_clean():
            assert True

        @pytest.mark.allow_wgpu_log
        def test_opted_out():
            logging.getLogger("wgpu").error("expected")
        """
    )
    r = pytester.runpytest_subprocess("-p", "no:cacheprovider")
    r.assert_outcomes(passed=2, failed=1)
    r.stdout.fnmatch_lines(["*wgpu logged during the test*", "*device error from callback*"])


@pytest.mark.allow_wgpu_log
def test_collector_sees_rust_side_warnings():
    # Rust log lines arrive on the same logger at WARNING; simulate one.
    with WgpuLogCollector() as logs:
        logging.getLogger("wgpu").warning("wgpu_hal::vulkan: something")
    assert len(logs.records) == 1
