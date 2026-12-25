import time

import numpy as np

from patina.core.gpu_timing import GpuTimer
from patina.testing.probe import Kernels, gaussian_weights


def test_gpu_timer_per_pass(gpu_device):
    k = Kernels(gpu_device)
    timer = GpuTimer(gpu_device)
    size = 512
    tv, th, tb = k.tex(size, "r32float"), k.tex(size, "r32uint"), k.tex(size, "r32float")
    w = gaussian_weights(0.004, size)
    jobs = [("noise", k.noise_job(size, 1, 2, 8, tv, th)),
            ("blur_x", k.blur_job(size, "r32float", tv, tb, w, (1, 0)))]
    k.run(jobs)  # warm
    gpu_device.queue.on_submitted_work_done_sync()
    t0 = time.perf_counter()
    k.run(jobs, timer)
    gpu_device.queue.on_submitted_work_done_sync()
    wall = (time.perf_counter() - t0) * 1e3
    ms = timer.read_ms()
    if not timer.enabled:
        assert ms == {}
        return
    assert set(ms) == {"noise", "blur_x"}
    assert all(v > 0 for v in ms.values())
    # GPU time cannot exceed the wall time around the submit by much
    assert sum(ms.values()) <= wall * 1.5 + 1.0
    assert np.isfinite(list(ms.values())).all()
