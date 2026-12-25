"""Hash every material channel of the presets and tests/recipes_good recipes (bit-identity check).

    PATINA_DEVICE=cpu .venv/bin/python scripts/hash_renders.py out/hashes_before.json [--size 256]

Compare two runs with ``--compare A.json B.json``. Used before/after changes that must not move a pixel
of existing (tiling) recipes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def render_all(size: int) -> dict:
    from patina.core.evaluator import evaluate
    from patina.lang.interp import compile_file

    out = {}
    files = sorted((ROOT / "presets").glob("*.pat")) + sorted((ROOT / "tests" / "recipes_good").glob("*.pat"))
    for f in files:
        res = compile_file(f)
        if not res.ok:
            out[str(f.relative_to(ROOT))] = {"error": [d.code for d in res.diagnostics]}
            continue
        doc = res.ir
        names = list(doc.get("outputs") or {}) or list(doc.get("names") or {})
        r = evaluate(doc, size=(size, size), outputs=names)
        out[str(f.relative_to(ROOT))] = {n: hashlib.sha256(a.tobytes()).hexdigest()[:16]
                                         for n, a in sorted(r.fields.items())}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        x, y = (json.loads(Path(p).read_text(encoding="utf-8")) for p in a.compare)
        bad = [(k, n) for k in sorted(set(x) | set(y)) for n in sorted(set(x.get(k, {})) | set(y.get(k, {})))
               if x.get(k, {}).get(n) != y.get(k, {}).get(n)]
        for k, n in bad:
            print(f"DIFF {k} {n}")
        print(f"{len(x)} recipes, {sum(len(v) for v in x.values())} channels, {len(bad)} differ")
        return 1 if bad else 0
    h = render_all(a.size)
    Path(a.out).write_text(json.dumps(h, indent=1, sort_keys=True), encoding="utf-8")
    print(f"{len(h)} recipes written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
