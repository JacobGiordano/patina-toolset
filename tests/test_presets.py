"""The materials in presets/: every layer renders, and not one pixel moves unless it is meant to.

tests/golden/presets.json has the sha256 of each channel at 256 px, recorded on the renderer that golden_device.py names. After a change
that is meant to be seen, look at the pictures and write the file again with PATINA_UPDATE_GOLDENS=1.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from golden_device import need_the_recorded_renderer

from patina.cli import load
from patina.core.evaluator import Evaluator

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = Path(__file__).resolve().parent / "golden" / "presets.json"
NAMES = sorted(p.stem for p in (ROOT / "presets").glob("*.pat"))
CHANNELS = ["albedo", "roughness", "height", "normal", "ao"]


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def _render(ev, name):
    doc, _, _ = load(str(ROOT / "presets" / f"{name}.pat"), require_material=True)
    return ev.evaluate(doc, size=(256, 256), outputs=CHANNELS).fields


@pytest.mark.parametrize("name", NAMES)
def test_every_channel_is_finite_and_not_flat(ev, name):
    for ch, a in _render(ev, name).items():
        assert np.isfinite(a).all(), ch
        assert ch == "ao" or a[..., :3].std() > 1e-4, f"{ch} is one flat value"


@pytest.mark.parametrize("name", NAMES)
def test_no_pixel_moved(ev, name):
    update = os.environ.get("PATINA_UPDATE_GOLDENS") == "1"
    if not update:
        need_the_recorded_renderer(ev.adapter)
    got = {ch: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for ch, a in _render(ev, name).items()}
    data = json.loads(GOLDEN.read_text(encoding="utf-8")) if GOLDEN.exists() else {}
    if update:
        GOLDEN.write_text(json.dumps({**data, name: got}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        pytest.skip("written again")
    assert got == data[name]
