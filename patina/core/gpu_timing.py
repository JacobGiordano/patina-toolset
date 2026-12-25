"""Per-dispatch GPU timing with timestamp queries, with a CPU fallback.

wgpu-native resolves timestamps as raw ticks; nanoseconds = ticks * period,
where period comes from ``wgpuQueueGetTimestampPeriod`` (not wrapped by
wgpu-py 0.33, so we call it through the FFI).

Usage::

    timer = GpuTimer(device, max_passes=64)
    enc = device.create_command_encoder()
    cp = enc.begin_compute_pass(timestamp_writes=timer.pass_writes("noise"))
    ...
    cp.end()
    timer.resolve(enc)
    device.queue.submit([enc.finish()])
    print(timer.read_ms())   # {"noise": 1.23, ...}

If the device has no ``timestamp-query`` feature, ``pass_writes`` returns
None (the pass runs untimed) and ``read_ms`` returns {}; callers then fall back
to CPU wall time around submit + ``queue.on_submitted_work_done_sync()``.
"""

from __future__ import annotations


import numpy as np


def timestamp_period(device) -> float:
    from wgpu.backends.wgpu_native._ffi import lib

    return float(lib.wgpuQueueGetTimestampPeriod(device.queue._internal))


class GpuTimer:
    def __init__(self, device, max_passes=64):
        import wgpu

        self.device = device
        self.enabled = "timestamp-query" in device.features
        self.max_passes = max_passes
        self.labels: list[str] = []
        if not self.enabled:
            return
        self.period_ns = timestamp_period(device)
        self.qs = device.create_query_set(type="timestamp", count=2 * max_passes)
        self.resolve_buf = device.create_buffer(
            size=16 * max_passes,
            usage=wgpu.BufferUsage.QUERY_RESOLVE | wgpu.BufferUsage.COPY_SRC,
        )
        self.read_buf = device.create_buffer(
            size=16 * max_passes,
            usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST,
        )

    def reset(self):
        self.labels = []

    def pass_writes(self, label: str):
        if not self.enabled:
            return None
        i = len(self.labels)
        if i >= self.max_passes:
            raise RuntimeError("GpuTimer: too many passes; raise max_passes")
        self.labels.append(label)
        return {
            "query_set": self.qs,
            "beginning_of_pass_write_index": 2 * i,
            "end_of_pass_write_index": 2 * i + 1,
        }

    def resolve(self, encoder):
        if not self.enabled or not self.labels:
            return
        n = 2 * len(self.labels)
        encoder.resolve_query_set(self.qs, 0, n, self.resolve_buf, 0)
        encoder.copy_buffer_to_buffer(self.resolve_buf, 0, self.read_buf, 0, 8 * n)

    def read_ms(self) -> dict[str, float]:
        """Map, read and unmap. Call after the submit that contains resolve()."""
        if not self.enabled or not self.labels:
            return {}
        n = 2 * len(self.labels)
        import wgpu

        self.read_buf.map_sync(wgpu.MapMode.READ, 0, 8 * n)
        ticks = np.frombuffer(self.read_buf.read_mapped(0, 8 * n), dtype=np.uint64).copy()
        self.read_buf.unmap()
        out: dict[str, float] = {}
        for i, label in enumerate(self.labels):
            dt = int(ticks[2 * i + 1]) - int(ticks[2 * i])
            ms = dt * self.period_ns / 1e6
            out[label] = out.get(label, 0.0) + ms
        return out
