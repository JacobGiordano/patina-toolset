"""Rewrite the UV pack and UV-space raster goldens (tests/goldens/mesh_uv/).

Run on lavapipe only (the golden device):

    PATINA_DEVICE=cpu .venv/bin/python scripts/update_mesh_uv_goldens.py

Writes ``<sample>.json`` (hashes and pack numbers) and ``<sample>/<map>.png`` previews per sample.
Look at the previews before committing new goldens.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from patina.mesh import raster  # noqa: E402
from patina.testing import mesh_samples  # noqa: E402

OUT = ROOT / "tests" / "goldens" / "mesh_uv"


def main() -> int:
    if os.environ.get("PATINA_DEVICE", "").lower() != "cpu":
        print("set PATINA_DEVICE=cpu: goldens are made on lavapipe", file=sys.stderr)
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    for name in mesh_samples.SAMPLES:
        rec, layout, maps = mesh_samples.golden_record(name)
        (OUT / f"{name}.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
        paths = raster.save_previews(maps, OUT / name, layout.mesh)
        print(f"{name}: {rec['islands']} islands, {rec['covered_texels']} texels, "
              f"overlap {rec['overlap_texels']}; previews in {paths[0].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
