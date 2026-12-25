"""Import Megascans surface zips as 2K working copies into reference/quixel/<Name>/.

Usage: .venv/bin/python -I scripts/import_megascans.py /path/to/folder/with/zips [--res 2048] [--heights]

Megascans assets are licensed to the user (Fab), not redistributable: reference/ is git-ignored and
these copies must never be committed. The source zips are only read, never changed.
Maps are written as 8-bit PNG from the zip's jpg files, named albedo/normal/roughness/ao/displacement/metalness/opacity.png, plus the asset's json.

The height comes from the zip's EXR (32-bit float; the jpg often uses only 20 to 60 of its 256 grey levels): height.png is 16 bit with
the lowest point at 0 and the highest at 65535, and height.json says how many metres lie between them, read once from the slopes of the
set's own normal map (patina/tex/height_fit.py). A set imported before that existed gets both files on the next run; its other files stay
as they are. --heights writes them again. Reading EXR takes Blender (its Python has OpenImageIO), found as for meshes ($PATINA_BLENDER);
without it the jpg is used, and said so.
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from patina.tex import scan as S  # noqa: E402
MAPS = {
    "albedo": "albedo",
    "basecolor": "albedo",
    "normal": "normal",
    "roughness": "roughness",
    "ao": "ao",
    "displacement": "displacement",
    "metalness": "metalness",
    "opacity": "opacity",
}
NAME_RE = re.compile(r"^(?P<name>.+)_(?P<id>[a-z0-9]+)_(?P<res>\d+K)_surface_ms\.zip$")


def _resize(img: Image.Image, res: int) -> Image.Image:
    return img if img.size == (res, res) else img.resize((res, res), Image.Resampling.LANCZOS)


READ_EXR = """
import io, sys, numpy as np, OpenImageIO as oiio
f = oiio.ImageInput.open(sys.argv[1])
if not f: sys.exit(oiio.geterror())
s = f.spec()
a = f.read_image(0, 0, 0, 1, "float")
if a is None: sys.exit(f.geterror())
b = io.BytesIO()
np.save(b, np.asarray(a, np.float32).reshape(s.height, s.width))
sys.stdout.buffer.write(b.getbuffer())
"""


def _exr_python() -> str:
    """Blender's own Python, which reads EXR."""
    from patina.mesh.client import WorkerError, find_blender

    try:
        found = sorted(find_blender().resolve().parent.glob("*/python/bin/python3*"))
    except WorkerError as e:
        raise OSError(e.message) from None
    if not found:
        raise OSError("this Blender has no Python of its own next to it")
    return str(found[0])


def read_exr(data: bytes) -> np.ndarray:
    """The first channel of an EXR file as float32 (h, w). The licensed file is on disk only while it is read."""
    with tempfile.TemporaryDirectory(prefix="patina-exr-") as tmp:
        f = pathlib.Path(tmp) / "d.exr"
        f.write_bytes(data)
        r = subprocess.run([_exr_python(), "-I", "-c", READ_EXR, str(f)], capture_output=True, timeout=600)
    if r.returncode:
        raise OSError("the EXR cannot be read: " + (r.stderr.decode(errors="replace").strip().splitlines() or ["no message"])[-1][-200:])
    return np.load(io.BytesIO(r.stdout))


def write_height(out: pathlib.Path, z: zipfile.ZipFile) -> str:
    """height.png and height.json of a set from the finest displacement in its zip."""
    files = {pathlib.PurePosixPath(i.filename).suffix.lower(): i for i in z.infolist()
             if i.filename.lower().endswith(("displacement.exr", "displacement.jpg"))}
    if not files:
        return "no displacement"
    note, h = "", None
    if ".exr" in files:
        used = files[".exr"]
        try:
            h = read_exr(z.read(used))
        except (OSError, subprocess.TimeoutExpired) as e:
            note = f" (8 bit, {e})"
    if h is None:
        if ".jpg" not in files:
            return "no height" + note
        used = files[".jpg"]
        h = np.asarray(Image.open(io.BytesIO(z.read(used))).convert("L"), np.float32) / 255
    with Image.open(out / "normal.png") as im:
        normal = np.asarray(im.convert("RGB"), np.float32) / 255
    raw = [float(h.min()), float(h.max())]
    size = (normal.shape[1], normal.shape[0])
    if h.shape != normal.shape[:2]:
        h = np.asarray(Image.fromarray(h).resize(size, Image.Resampling.LANCZOS))
    lo, hi = float(h.min()), float(h.max())
    meta = {e.get("key"): e.get("value") for e in json.loads((out / "asset.json").read_text())["meta"]}
    area = [float(x) for x in re.findall(r"[0-9.]+", meta["scanArea"])[:2]]
    stated = float(re.match(r"[0-9.]+", meta["height"])[0])
    depth, agreement = S.fit_depth_m(h, normal, area)
    source = "slopes of normal.png"
    if not depth:
        depth, source = stated, "asset.json: normal.png shows another relief"
    unit = (h - lo) / (hi - lo) if hi > lo else np.zeros_like(h)
    Image.fromarray((unit * 65535 + 0.5).astype(np.uint16)).save(out / S.HEIGHT_MAP)
    (out / S.HEIGHT_FILE).write_text(json.dumps({
        "depth_m": round(depth, 6), "from": source, "agreement": round(agreement, 3), "stated_m": stated,
        "displacement": pathlib.PurePosixPath(used.filename).name, "displacement_range": [round(v, 6) for v in raw],
        "about": "height.png: 0 is the lowest point, 65535 the highest, depth_m metres above it"}, indent=2) + "\n")
    return f"{1000 * depth:.1f} mm deep from the {source} (agreement {agreement:.2f}; stated {1000 * stated:g} mm)" + note


def import_zip(path: pathlib.Path, res: int, heights: bool = False) -> str:
    m = NAME_RE.match(path.name)
    name = f"{m['name']}_{m['id']}" if m else path.stem
    out = ROOT / "reference" / "quixel" / name
    if (out / "import.json").exists():
        if not heights and (out / S.HEIGHT_FILE).exists() and (out / S.HEIGHT_MAP).exists():
            return f"{name}: already imported"
        with zipfile.ZipFile(path) as z:
            return f"{name}: height added, {write_height(out, z)}"
    out.mkdir(parents=True, exist_ok=True)
    done = []
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            fn = pathlib.PurePosixPath(info.filename).name
            low = fn.lower()
            if low.endswith(".json"):
                (out / "asset.json").write_bytes(z.read(info))
                continue
            if low.endswith("_preview.png"):
                _resize(Image.open(io.BytesIO(z.read(info))).convert("RGB"), 512).save(out / "preview.png")
                continue
            if not low.endswith(".jpg"):
                continue
            key = low.rsplit("_", 1)[-1][:-4]
            if key not in MAPS:
                continue
            img = Image.open(io.BytesIO(z.read(info)))
            mode = "RGB" if MAPS[key] in ("albedo", "normal") else "L"
            img = _resize(img.convert(mode), res)
            img.save(out / f"{MAPS[key]}.png")
            done.append(MAPS[key])
        deep = write_height(out, z)
    meta = {"source_zip": str(path), "resolution": res, "maps": sorted(set(done)),
            "normal_convention": "OpenGL, green up (measured on every imported set against the displacement; asset.json may say DirectX)",
            "licence": "Megascans via Fab, licensed to the user: do not commit or redistribute"}
    (out / "import.json").write_text(json.dumps(meta, indent=2) + "\n")
    return f"{name}: {', '.join(sorted(set(done)))}; {deep}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=pathlib.Path)
    ap.add_argument("--res", type=int, default=2048)
    ap.add_argument("--heights", action="store_true", help="write height.png and height.json again for sets that have them")
    a = ap.parse_args()
    zips = sorted(a.folder.glob("*_surface_ms.zip"))
    if not zips:
        print(f"no *_surface_ms.zip in {a.folder}", file=sys.stderr)
        return 1
    for zp in zips:
        print(import_zip(zp, a.res, a.heights), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
