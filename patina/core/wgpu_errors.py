"""Catch wgpu errors that wgpu-py only logs.

wgpu-py raises for errors that happen inside the API call that caused them
(shader compile, pipeline creation, bind group creation, encoder finish), but
errors reported later by wgpu-core through the uncaptured-error callback (for
example at queue.submit) are only written to the ``wgpu`` logger. A test that
ignores the log passes with a black texture.

Two traps found while probing wgpu:

1. wgpu-py de-duplicates log messages per thread: the 2nd to 9th copy of the
   same message (digits ignored) is shortened, and from the 10th on nothing is
   logged at all. A collector therefore resets that counter when it starts.
2. Rust-side log messages (wgpu-core/hal warnings) go to the same logger at
   WARNING level, so "any record at WARNING or above" is the right filter.

Usage::

    with WgpuLogCollector() as logs:
        ...run gpu work...
    logs.raise_if_any()
"""

from __future__ import annotations

import logging


class WgpuLoggedError(RuntimeError):
    pass


def _reset_dedup_counts() -> None:
    try:
        from wgpu.backends.wgpu_native._api import error_handler
    except Exception:  # pragma: no cover - backend not loaded
        return
    data = error_handler._per_thread_data
    if hasattr(data, "error_message_counts"):
        data.error_message_counts.clear()


class WgpuLogCollector(logging.Handler):
    """Collects every record at `level` or above from the ``wgpu`` logger."""

    def __init__(self, level=logging.WARNING):
        super().__init__(level)
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)

    def __enter__(self):
        # wgpu installs its own Logger subclass for "wgpu" at import and asserts it;
        # creating the logger first (a test that runs before any wgpu import, e.g.
        # in a fresh xdist worker) breaks that import. Import it before touching it.
        import wgpu  # noqa: F401

        _reset_dedup_counts()
        logging.getLogger("wgpu").addHandler(self)
        return self

    def __exit__(self, *exc):
        logging.getLogger("wgpu").removeHandler(self)
        return False

    def messages(self) -> list[str]:
        return [f"{r.levelname}: {r.getMessage()}" for r in self.records]

    def raise_if_any(self):
        if self.records:
            raise WgpuLoggedError(
                "wgpu logged errors:\n" + "\n---\n".join(self.messages())
            )
