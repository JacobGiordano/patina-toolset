"""Rewrite the AO bake golden (tests/goldens/mesh_bake/).

Needs the pinned Blender (Cycles runs on the CPU; the golden is the same on any machine with that Blender).
Needs Blender (scripts/fetch_toolchain.sh blender):

    PATINA_DEVICE=cpu .venv/bin/python scripts/update_mesh_bake_goldens.py

Writes ``ao_scene.json`` (mesh hash, settings, texel counts, mean), ``ao_scene.npy`` (the AO, float16) and
``ao_scene.png`` (a preview). Look at the preview before committing a new golden.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from patina.testing import mesh_samples  # noqa: E402

OUT = ROOT / "tests" / "goldens" / "mesh_bake"


def main() -> int:
    if os.environ.get("PATINA_DEVICE", "").lower() != "cpu":
        print("set PATINA_DEVICE=cpu: the raster half of the golden is made on lavapipe", file=sys.stderr)
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    rec, st = mesh_samples.ao_golden_record()
    (OUT / "ao_scene.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
    np.save(OUT / "ao_scene.npy", st.ao.ao.astype(np.float16), allow_pickle=False)
    Image.fromarray(np.round(np.clip(st.ao.ao, 0, 1) * 255).astype(np.uint8), "L").save(OUT / "ao_scene.png")
    print(f"ao_scene: {rec['covered_texels']} texels, mean {rec['mean']}, filled {rec['filled_texels']}, "
          f"dropped {rec['dropped_texels']}; wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
