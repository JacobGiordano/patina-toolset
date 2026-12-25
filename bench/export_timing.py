"""Export timings ("4K evaluate plus GPU mips under 2 s; file encoding reported separately").

    PATINA_DEVICE=5080 .venv/bin/python bench/export_timing.py              # the target run (main runs it)
    PATINA_DEVICE=cpu  .venv/bin/python bench/export_timing.py --size 2048  # lavapipe: numbers only

Warm, in process: one small export first compiles every pipeline, then ``--repeat`` exports at
``--size``. Prints evaluate, GPU mips (upload, dispatch, packed readback) and their sum against the
target, then the file stage (bc7enc strips in parallel, PNG, DDS and USD writing) on its own line.
Output goes to out/bench_export
(git-ignored) and is deleted afterwards unless --keep.
"""

from __future__ import annotations

import argparse
import shutil
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TARGET_MS = 2000.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--recipe", default=str(ROOT / "tests" / "data" / "painted_metal.pat"))
    ap.add_argument("--size", type=int, default=4096)
    ap.add_argument("--profile", default="remix", choices=("png", "remix", "remix-png"))
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--keep", action="store_true", help="keep the exported files")
    a = ap.parse_args()

    from patina.export import export_material_full

    out = ROOT / "out" / "bench_export"
    export_material_full(a.recipe, out / "warm", 256, a.profile)          # compile pipelines
    rows = []
    for i in range(a.repeat):
        r = export_material_full(a.recipe, out / f"run{i}", a.size, a.profile)
        rows.append(r.timings)
        print(f"run {i}: evaluate {r.timings['evaluate_ms']:.0f} ms, mips {r.timings['mips_ms']:.0f} ms, "
              f"files {r.timings['files_ms']:.0f} ms", flush=True)
    adapter, jobs = r.settings["adapter"], r.settings["jobs"]
    med = {k: statistics.median(t[k] for t in rows) for k in rows[0]}
    total_bytes = sum(f.bytes for f in r.files)
    print()
    print(f"recipe   {Path(a.recipe).name}, {a.size} px, profile {a.profile}, adapter {adapter}, "
          f"encoder jobs {jobs}, median of {a.repeat}")
    print(f"evaluate             {med['evaluate_ms']:9.1f} ms")
    print(f"GPU mips + packing   {med['mips_ms']:9.1f} ms  (upload {med['mips_upload_ms']:.1f}, "
          f"dispatch {med['mips_compute_ms']:.1f}, readback {med['mips_readback_ms']:.1f})")
    verdict = "meets" if med["evaluate_and_mips_ms"] < TARGET_MS else "MISSES"
    print(f"evaluate + mips      {med['evaluate_and_mips_ms']:9.1f} ms  ({verdict} the {TARGET_MS:.0f} ms "
          f"target, which applies on the 5080)")
    print(f"file encoding        {med['files_ms']:9.1f} ms  (bc7enc, PNG, DDS, USD; reported separately)")
    print(f"  of which          bc7enc {med['bc7enc_busy_ms']:.0f} ms over {r.timings['bc7enc_jobs']} jobs, "
          f"PNG {med['png_busy_ms']:.0f} ms (summed job time; jobs run in parallel)")
    print(f"total                {med['total_ms']:9.1f} ms  ({len(r.files)} files, {total_bytes / 1e6:.1f} MB)")
    if not a.keep:
        shutil.rmtree(out, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
