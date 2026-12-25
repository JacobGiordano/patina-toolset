"""Measures the scans in reference/quixel and writes the limits of the realism check: patina/preview/surface_ranges.json.

    PATINA_DEVICE=cpu .venv/bin/python scripts/measure_surface_ranges.py [--scans reference/quixel]

For each scan: the numbers of patina/preview/surface.py, and the same numbers after three faults with a known cause (enlarged from a quarter
of itself, its pixels shuffled, noise with its histogram and its strength at every size). The check puts each limit between the scans and
the fault. Run it again when scans are added (their kind comes from the name of the folder: KIND_WORDS in patina/preview/surface.py) or when a
measure changes. Only numbers are written, no pixels and no names. About 15 seconds per scan, --jobs at once.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from patina.preview import realism, surface  # noqa: E402

def _each(a: np.ndarray, f) -> np.ndarray:
    return f(a) if a.ndim == 2 else np.stack([f(a[..., i]) for i in range(a.shape[-1])], -1)


def _unit(n: np.ndarray) -> np.ndarray:
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)


def _maps(maps: dict, f) -> dict:
    out = {k: _each(v, f) if isinstance(v, np.ndarray) else v for k, v in maps.items()}
    return {**out, "normal": _unit(out["normal"])}


def enlarged(maps: dict) -> dict:
    """A quarter of the tile, enlarged to the whole."""
    n = maps["rough"].shape[0]
    return _maps(maps, lambda a: np.asarray(Image.fromarray(a[:n // 2, :n // 2]).resize((n, n), Image.Resampling.BICUBIC)))


def shuffled(maps: dict) -> dict:
    """The same pixels in any order."""
    order = np.random.default_rng(0).permutation(maps["rough"].size)
    return _maps(maps, lambda a: a.ravel()[order].reshape(a.shape))


def scrambled(maps: dict, seed: int = 0) -> dict:
    """Noise with the same values and the same strength at every size of detail; the normals are those of the scrambled height."""
    n = maps["rough"].shape[0]
    turn = np.fft.rfft2(np.random.default_rng(seed).standard_normal((n, n)))
    turn /= np.maximum(np.abs(turn), 1e-9)

    def one(a):
        noise = np.fft.irfft2(np.abs(np.fft.rfft2(a)) * turn, s=(n, n)).ravel()
        out = np.empty(n * n, np.float32)
        out[np.argsort(noise)] = np.sort(a.ravel())
        return out.reshape(n, n)

    out = {k: _each(maps[k], one) for k in ("albedo", "rough", "height")}
    gx, gy = (np.roll(out["height"], -1, a) - np.roll(out["height"], 1, a) for a in (1, 0))
    sx, sy = surface.slopes(maps["normal"])
    k = np.sqrt(((sx ** 2).mean() + (sy ** 2).mean()) / max(float((gx ** 2).mean() + (gy ** 2).mean()), 1e-12))
    return {**out, "normal": _unit(np.stack([-gx * k, -gy * k, np.ones_like(gx)], -1))}


FAULTS = {"enlarged": enlarged, "static": shuffled, "noise": scrambled}


def one(job: tuple[pathlib.Path, str]) -> dict:
    folder, kind = job
    maps = realism.folder_maps(folder)
    row = {"kind": kind, "real": surface.measure(maps)}
    if kind == "masonry" and maps.get("tile_size"):
        courses = realism.courses(maps["albedo"])
        row["real"]["course_cm"] = 100 * maps["tile_size"][1] / courses if courses else None
    if kind not in surface.NOT_SOLID:
        need = {k: [m for m, (_, f) in surface.HARD.items() if f == k] for k in FAULTS}
        for k, f in FAULTS.items():
            got = surface.measure(f(maps))
            row[k] = {m: got.get(m) for m in need[k]}
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scans", type=pathlib.Path, default=ROOT / "reference" / "quixel")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    todo = [(f, kind) for f in sorted(a.scans.iterdir()) if f.is_dir() and (kind := surface.kind_of(f.name))]
    short = lambda x: {k: round(v, 4) if isinstance(v, float) else v for k, v in x.items()}  # noqa: E731
    done: dict = {}
    with ProcessPoolExecutor(a.jobs) as pool:
        for (folder, kind), row in zip(todo, pool.map(one, todo)):
            done[f"{kind} {1 + sum(r['kind'] == kind for r in done.values())}"] = {k: short(v) if isinstance(v, dict) else v for k, v in row.items()}
            print(folder.name, flush=True)
    solid = [r for r in done.values() if r["kind"] not in surface.NOT_SOLID]
    lines = ",\n".join(f"  {json.dumps(n)}: {json.dumps(r)}" for n, r in done.items())
    edges = surface.fault_edges({k: [r[k] for r in solid] for k in FAULTS})
    surface.RANGE_FILE.write_text(f'{{\n "about": "Written by scripts/measure_surface_ranges.py, do not edit: numbers of real scans at {surface.SIZE} pixels, '
                                  f'and of the same scans with one fault each.",\n "faults": {json.dumps(edges)},\n "measured": {{\n{lines}\n }}\n}}\n')
    print(f"wrote {surface.RANGE_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
