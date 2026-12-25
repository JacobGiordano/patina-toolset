"""Warm timing of the texture sheet (512 px sheet under 200 ms warm on the 5080).

Usage: PATINA_DEVICE=cpu .venv/bin/python bench/sheet_timing.py [recipe] [--size 512] [--runs 5]
       [--map CH=NAME ...]

Runs the CLI's own path in process (evaluate once, then the sheet from the evaluated fields; the
sheet never re-evaluates the graph) and prints the median of each part after one warm-up run.
Without --map and without material(...) in the recipe, the sheet of its last value is timed.
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's patina, not the venv's

from patina import cli
from patina.preview import sheet as SH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recipe", nargs="?", default="tests/recipes_preview/panels_map.pat")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--width", type=int, default=1536)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--map", action="append")
    a = ap.parse_args()
    if a.map is None and a.recipe.endswith("panels_map.pat"):
        a.map = ["albedo=paint", "height=height", "roughness=rough", "metallic=metal", "ao=occl"]
    ns = argparse.Namespace(map=a.map, output=None, size=a.size, profile=True, relief=0.02)
    rows = []
    for i in range(a.runs + 1):
        t0 = time.perf_counter()
        pm, diags, res, doc, ev = cli._preview_of(a.recipe, ns)
        t1 = time.perf_counter()
        sr = SH.render_sheet(pm, width=a.width, title=a.recipe, adapter=res.adapter, diags=diags,
                             timings={"evaluate": ev}, node_timings=res.timings, profile=True)
        t2 = time.perf_counter()
        if i:
            rows.append({"evaluate": (t1 - t0) * 1e3, "sheet": (t2 - t1) * 1e3,
                         "sheet GPU": sr.timings.get("sheet GPU", float("nan")),
                         "total": (t2 - t0) * 1e3})
    print(f"{a.recipe} at {a.size}, sheet {a.width} px wide, on {res.adapter}; median of {a.runs} warm runs:")
    for k in rows[0]:
        print(f"  {k:<10} {statistics.median(r[k] for r in rows):8.1f} ms")


if __name__ == "__main__":
    main()
