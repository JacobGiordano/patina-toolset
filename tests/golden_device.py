"""Exact values are only the same on the same software renderer: which one the recorded hashes come from.

Another Mesa or LLVM rounds a little differently, so on any other device those tests skip; everything else runs everywhere."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

FILE = Path(__file__).resolve().parent / "golden" / "device.json"


def driver() -> str:
    from patina.core.device import list_adapters

    return next((r.description for r in list_adapters() if r.adapter_type == "CPU"), "none")


def need_the_recorded_renderer(adapter: str) -> None:
    want = json.loads(FILE.read_text(encoding="utf-8"))["driver"]
    if "llvmpipe" not in adapter.lower() and "lavapipe" not in adapter.lower() or driver() != want:
        pytest.skip(f"the hashes were recorded on lavapipe, {want}")
