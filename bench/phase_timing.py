"""Where an evaluation's time goes: host phases and per-node GPU time.

Usage:
    PATINA_DEVICE=gpu .venv/bin/python bench/phase_timing.py presets/old_brick_wall.pat [--size 512]
        [--runs 7] [--gpu-nodes 12] [--json]

Warm, in process, with the pool budget export uses at that size: one evaluation compiles the pipelines, then ``--runs`` evaluations of the recipe's
material channels are timed. Prints the median wall time and the median of each host phase from
``EvalResult.stats["phase_ms"]`` (prepare, plan, pipelines, record, submit, wait for the GPU,
readback), the time outside ``_evaluate`` (layer-stack expansion, NaN check), and, from one extra
``profile=True`` run, the node types with the most GPU time (timestamp queries per pass).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's patina


def measure(recipe: str, size: int, runs: int, gpu_nodes: int = 12) -> dict:
    from patina import cli
    from patina.core.evaluator import evaluate
    from patina.preview import material as M

    doc, _, _ = cli.load(recipe)
    refs = M.material_outputs(doc) or [list(doc.get("names", {}))[-1]]
    evaluate(doc, size=(size, size), outputs=refs)   # warm-up: pipelines, pool
    walls, phases = [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        r = evaluate(doc, size=(size, size), outputs=refs)
        walls.append((time.perf_counter() - t0) * 1e3)
        phases.append(r.stats["phase_ms"])
    ph = {k: statistics.median(p[k] for p in phases) for k in phases[0]}
    wall = statistics.median(walls)
    ph["outside"] = statistics.median(w - sum(p.values()) for w, p in zip(walls, phases))
    rp = evaluate(doc, size=(size, size), outputs=refs, profile=True)
    tim = dict(rp.timings or {})
    tim.pop("total", None)
    types = {n["id"]: n["type"] for n in doc["nodes"]}
    by_type: dict[str, float] = {}
    for k, v in tim.items():
        t = types.get(k.split(":")[0], k.split(":")[-1] if ":" in k else k)
        by_type[t] = by_type.get(t, 0.0) + v
    top = sorted(by_type.items(), key=lambda kv: -kv[1])[:gpu_nodes]
    return {"recipe": recipe, "size": size, "adapter": r.adapter, "wall_ms": wall,
            "phase_ms": ph, "gpu_ms_sum": sum(tim.values()), "gpu_by_type": dict(top),
            "nodes": r.stats["nodes"], "passes": r.stats["passes"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recipe", nargs="+")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--runs", type=int, default=7)
    ap.add_argument("--gpu-nodes", type=int, default=12)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    for recipe in a.recipe:
        m = measure(recipe, a.size, a.runs, a.gpu_nodes)
        if a.json:
            print(json.dumps(m))
            continue
        print(f"{recipe} at {a.size} on {m['adapter']}: {m['nodes']} nodes, {m['passes']} passes, "
              f"median of {a.runs} warm runs")
        print(f"  wall            {m['wall_ms']:8.1f} ms")
        for k, v in m["phase_ms"].items():
            print(f"    {k:<13} {v:8.1f} ms")
        print(f"  GPU time (timestamps, one profiled run): {m['gpu_ms_sum']:.1f} ms; by node type:")
        for k, v in m["gpu_by_type"].items():
            print(f"    {k:<22} {v:8.2f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
