"""The three speed targets for a list of recipes, warm, in process.

    PATINA_DEVICE=gpu .venv/bin/python bench/targets.py presets/*.pat [--runs 5] [--json]
    PATINA_DEVICE=gpu .venv/bin/python bench/targets.py --ab OTHER_CHECKOUT presets/*.pat --rounds 3

- sheet512: the 512 px sheet as bench/sheet_timing.py times it (compile the recipe, evaluate its
  material channels with per-pass GPU timings, render the 1536 px sheet); target 200 ms.
- eval2k: evaluate every material channel at 2048 px as ``patina export`` does; target 500 ms.
- eval4k_mips: evaluate at 4096 px plus GPU mips and packing, exactly the steps of
  ``export_material_full`` before the file stage (the remix profile: mips on); target 2000 ms.

Each number is the median of ``--runs`` timed runs after one warm-up. With ``--ab DIR``, this
script runs itself from DIR (another checkout, e.g. ``git archive main`` unpacked) and from this
checkout alternately, ``--rounds`` times each in fresh processes, so a busy machine slows both
sides alike; it prints the median over rounds of each side's medians.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = {"sheet512": 200.0, "eval2k": 500.0, "eval4k_mips": 2000.0}


def _sheet512(recipe: str, runs: int) -> float:
    from patina import cli
    from patina.preview import sheet as SH

    ns = argparse.Namespace(map=None, output=None, size=512, profile=True, relief=0.02)
    rows = []
    for i in range(runs + 1):
        t0 = time.perf_counter()
        pm, diags, res, doc, ev = cli._preview_of(recipe, ns)
        SH.render_sheet(pm, width=1536, title=recipe, adapter=res.adapter, diags=diags,
                        timings={"evaluate": ev}, node_timings=res.timings, profile=True)
        if i:
            rows.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(rows)


def _export_eval(ev, doc, size):
    return ev.evaluate(doc, size=(size, size))


def _eval2k(recipe: str, runs: int) -> float:
    from patina import cli
    from patina.core.evaluator import get_evaluator

    ev, _ = get_evaluator()
    doc, _, _ = cli.load(recipe)
    rows = []
    for i in range(runs + 1):
        t0 = time.perf_counter()
        _export_eval(ev, doc, 2048)
        if i:
            rows.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(rows)


def _eval4k_mips(recipe: str, runs: int) -> tuple[float, float, float]:
    """(evaluate + mips, evaluate, mips): export_material_full's steps up to build_mips."""
    import numpy as np

    from patina import cli
    from patina.core.evaluator import get_evaluator
    from patina.export import (EMISSIVE_EPS, OPACITY_EPS, PACK_OCTA, PACK_SRGB, MapSpec, build_mips,
                               octa_normal_y)

    ev, _ = get_evaluator()
    doc, _, _ = cli.load(recipe)
    size = 4096
    rows = []
    for i in range(runs + 1):
        t0 = time.perf_counter()
        res = _export_eval(ev, doc, size)
        t1 = time.perf_counter()
        F = res.fields
        albedo = np.ascontiguousarray(F["albedo"], np.float32).copy()
        opacity = np.asarray(F.get("opacity", np.ones((size, size), np.float32)), np.float32)
        use_alpha = float(opacity.min()) < 1.0 - OPACITY_EPS
        albedo[..., 3] = np.clip(opacity, 0.0, 1.0) if use_alpha else 1.0
        emissive = np.asarray(F["emissive"], np.float32)
        e_max = float(np.max(emissive[..., :3]))
        flip = octa_normal_y() == "up"
        specs = [MapSpec("albedo", albedo, PACK_SRGB),
                 MapSpec("normal", np.asarray(F["normal"], np.float32), PACK_OCTA, normal=True,
                         flip_y=flip),
                 MapSpec("roughness", np.asarray(F["roughness"], np.float32)),
                 MapSpec("metallic", np.asarray(F["metallic"], np.float32)),
                 MapSpec("height", np.asarray(F["height"], np.float32))]
        if e_max > EMISSIVE_EPS:
            e = np.zeros((size, size, 4), np.float32)
            e[..., :3] = emissive[..., :3] / max(e_max, 1.0)
            e[..., 3] = 1.0
            specs.append(MapSpec("emissive", e, PACK_SRGB))
        build_mips(ev.device, specs)
        t2 = time.perf_counter()
        del res, F, albedo, opacity, emissive, specs
        if i:
            rows.append(((t2 - t0) * 1e3, (t1 - t0) * 1e3, (t2 - t1) * 1e3))
    return tuple(statistics.median(r[j] for r in rows) for j in range(3))


def measure(recipes: list[str], runs: int, which: list[str]) -> dict:
    out = {}
    for r in recipes:
        m = {}
        if "sheet512" in which:
            m["sheet512"] = _sheet512(r, runs)
        if "eval2k" in which:
            m["eval2k"] = _eval2k(r, runs)
        if "eval4k_mips" in which:
            m["eval4k_mips"], m["eval4k"], m["mips4k"] = _eval4k_mips(r, max(1, runs // 2))
        out[Path(r).stem] = m
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recipe", nargs="+")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--only", action="append", choices=list(TARGETS))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--ab", help="another checkout to compare against, run alternately")
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    which = a.only or list(TARGETS)
    recipes = [str(Path(r).resolve()) for r in a.recipe]
    if not a.ab:
        m = measure(recipes, a.runs, which)
        if a.json:
            print(json.dumps(m))
        else:
            for name, v in m.items():
                print(name, " ".join(f"{k} {x:.1f}" for k, x in v.items()))
        return 0
    sides = {"A": Path(a.ab).resolve(), "B": ROOT}
    got: dict[str, list[dict]] = {"A": [], "B": []}
    extra = sum((["--only", w] for w in which), [])
    for rnd in range(a.rounds):
        for side in ("A", "B") if rnd % 2 == 0 else ("B", "A"):
            script = ROOT / "bench" / "targets.py"
            env = dict(os.environ, PYTHONPATH=str(sides[side]))
            p = subprocess.run([sys.executable, str(script), "--root-run", str(sides[side]),
                                *recipes, "--runs", str(a.runs), "--json", *extra],
                               capture_output=True, text=True, cwd=sides[side], env=env)
            if p.returncode:
                sys.stderr.write(p.stderr)
                return p.returncode
            got[side].append(json.loads(p.stdout.strip().splitlines()[-1]))
            print(f"round {rnd} {side} done", file=sys.stderr, flush=True)
    names = list(got["A"][0])
    keys = list(got["A"][0][names[0]])
    res = {}
    for n in names:
        res[n] = {k: {s: statistics.median(g[n][k] for g in got[s]) for s in "AB"} for k in keys}
    if a.json:
        print(json.dumps({"A": str(sides["A"]), "B": str(sides["B"]), "median": res, "raw": got}))
    else:
        print(f"A = {sides['A']}\nB = {sides['B']}\nmedian over {a.rounds} rounds of per-process "
              f"medians (ms)")
        for n in names:
            print(n, "  ".join(f"{k} {v['A']:.0f} -> {v['B']:.0f}" for k, v in res[n].items()))
    return 0


if __name__ == "__main__":
    if "--root-run" in sys.argv:
        i = sys.argv.index("--root-run")
        root = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        sys.path.insert(0, root)
    else:
        sys.path.insert(0, str(ROOT))
    sys.exit(main())
