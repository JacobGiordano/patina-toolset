"""Scanned surface sets as material sources: ``scan("Brick_Modern_vhjmeaf", ...)`` (host side).

A scan set is a folder under the scan root with ``albedo.png``, ``roughness.png``, ``normal.png``,
``displacement.png``, ``ao.png`` and ``asset.json`` (Megascans metadata: ``meta`` entries
``scanArea`` "2x2 m" and ``height`` "0.049 m"), as written by ``scripts/import_megascans.py``, which adds
``height.png`` (16 bit, lowest to highest point, from the set's EXR) and ``height.json`` (its depth in metres).
The sets are licensed to the user only: nothing here copies them, and every render that uses one
goes to git-ignored folders.

What this module does (internals section 13, docs/language.md "Scanned surfaces"):

- ``scan_root()``: ``$PATINA_SCAN_ROOT``, else ``<repo>/reference/quixel`` (in a git worktree the
  main checkout's ``reference/quixel``).
- ``resolve(name)``: a set name to its files and physical size. Names are plain folder names:
  absolute paths, separators, ``..`` and anything whose real path (symlinks followed) leaves the
  root are refused (E219); a missing set is E218 with the closest names; a missing or unreadable
  file or size record is E220.
- ``layout(...)``: repeat, rotation and tile size in metres from ``repeat=`` / ``tile=`` and the
  set's physical size, and the relief that makes one height unit one ``unit`` (mm, cm, m).
- ``sample(...)``: the channels at a render size: wrapped, filtered resampling (a mip pyramid made
  with Pillow's antialiased bicubic, then the same filter for the last 4x to 8x, always over the
  wrapped source, so an 8K source is never point sampled), with rotation (quarter turns, the
  normal turned with it) and offset. Normals are filtered as vectors (like the mip chain a
  renderer makes of the scan's own normal map), renormalised, then turned into slopes. Decoded
  pyramids and sampled results live in a memory-bounded LRU cache (``$PATINA_SCAN_CACHE_MB``,
  default 1024).
- ``prepare_document(doc, size, feeds)``: the evaluator's hook. Every ``scan`` record of an IR
  document becomes an upload (``__feed__``) of the channels the document reads. Uploads are the
  same bytes on every device, so CPU and GPU renders of a scan agree exactly up to the nodes after
  it.

Units. The height output is 0 at the lowest point of the scan and the set's depth at the highest, in the
chosen ``unit`` (default cm). The depth is ``depth_m`` of ``height.json``; without that file it is read from
the slopes of the set's own normal map (``height_fit.py``). The ``height`` metadata is not used for it:
grey levels times that number were from 1.5 times too deep to 20 times too flat on the imported sets.
It counts only when the normal map shows another relief than the height map.
One height unit is ``unit_m / tile_m`` of the tile width, which is the ``relief`` a material needs
for physically right normals (``scan(...).relief``); a procedural layer's ``thickness=2`` is then
2 cm. ``detail`` (Vec2) is the part of the scan's normal map its displacement does not explain:
``G_normal - G_height`` in height units per tile width, where ``G_normal`` is the normal map's
slope and ``G_height`` the slope of the sampled height (the same operator the material's
normal uses). The material adds the blended detail to its height slope, so a pass-through
material shows the scan's own normal map, and a layer that covers the scan removes its detail.
"""

from __future__ import annotations

import difflib
import json
import math
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent
ROOT_ENV = "PATINA_SCAN_ROOT"
CACHE_ENV = "PATINA_SCAN_CACHE_MB"
DEFAULT_CACHE_MB = 1024
SCAN_TYPE = "scan"
FILES = {"albedo": "albedo.png", "roughness": "roughness.png", "normal": "normal.png",
         "displacement": "displacement.png", "ao": "ao.png"}
META_FILE = "asset.json"
HEIGHT_MAP, HEIGHT_FILE = "height.png", "height.json"   # optional: 16 bit, lowest..highest; {"depth_m": metres between them}
UNITS = {"mm": 0.001, "cm": 0.01, "m": 1.0}
ROTATIONS = (0, 90, 180, 270)
NORMAL_Y = ("gl", "dx")
REPEAT_MAX = 64
LEVEL0_MAX = 4096          # sources above this are kept from their first mip level at or below it
NZ_MIN = 0.05              # normal z floor when a filtered normal is turned into slopes (slope <= 20)
FILTER_HEADROOM = 4        # the bicubic's share of a reduction: 4x to 8x (see _pick_level)
MAGNIFY_WARN = 1.5         # W290 when the render shows a scan texel over more than 1.5 texels
# outputs of a scan record, with field types (the language's scan(...) reads them)
OUTPUTS = {"albedo": "Color", "roughness": "Gray", "height": "Gray", "ao": "Gray", "normal": "Vec3",
           "normal_x": "Gray", "normal_y": "Gray", "normal_z": "Gray", "detail": "Vec2"}
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")


class ScanError(Exception):
    """A diagnostic-shaped error (code, message, hint, data)."""

    def __init__(self, code: str, message: str, hint: str | None = None, data: dict | None = None):
        super().__init__(message)
        self.code, self.message, self.hint, self.data = code, message, hint, data or {}

    def diagnostic(self, node=None) -> dict:
        d = {"code": self.code, "severity": "error", "message": self.message}
        if self.hint:
            d["hint"] = self.hint
        if node is not None:
            d["node"] = node
        if self.data:
            d["data"] = self.data
        return d


# --------------------------------------------------------------------------- the root and sets


def _main_checkout(repo: Path) -> Path | None:
    """In a git worktree (``.git`` is a file ``gitdir: <main>/.git/worktrees/<name>``) the main
    checkout's folder, else None."""
    g = repo / ".git"
    try:
        if not g.is_file():
            return None
        line = g.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not line.startswith("gitdir:"):
        return None
    gitdir = Path(line[7:].strip())
    if gitdir.parent.name != "worktrees" or gitdir.parent.parent.name != ".git":
        return None
    return gitdir.parent.parent.parent


def scan_root() -> Path:
    """The folder scan names are resolved under: ``$PATINA_SCAN_ROOT``, else
    ``<repo>/reference/quixel`` (from a git worktree: the main checkout's)."""
    env = os.environ.get(ROOT_ENV)
    if env:
        return Path(env).expanduser()
    own = REPO / "reference" / "quixel"
    if own.is_dir():
        return own
    main = _main_checkout(REPO)
    if main is not None and (main / "reference" / "quixel").is_dir():
        return main / "reference" / "quixel"
    return own


def list_sets(root: Path | None = None) -> list[str]:
    """Names of the folders under the root that hold an albedo map, sorted."""
    root = Path(root) if root is not None else scan_root()
    try:
        return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / FILES["albedo"]).is_file()
                      and not p.name.startswith("."))
    except OSError:
        return []


def suggestions(name: str, sets: list[str], n: int = 3) -> list[str]:
    """Closest set names: difflib on the whole name, then on the part before the id suffix, then
    case-insensitive substring matches."""
    out = difflib.get_close_matches(name, sets, n=n, cutoff=0.5)
    if not out:
        low = {s.lower(): s for s in sets}
        out = [low[m] for m in difflib.get_close_matches(name.lower(), list(low), n=n, cutoff=0.4)]
    if not out:
        stem = name.lower().split("_")[0]
        out = [s for s in sets if stem and stem in s.lower()][:n]
    return out


def _parse_metres(text, what: str, path: Path) -> float:
    m = re.match(r"^\s*([0-9]*\.?[0-9]+)\s*(mm|cm|m)?\s*$", str(text))
    if not m:
        raise ScanError("E220", f"scan set {path.parent.name!r}: {what} {text!r} in {path.name} is not a length",
                        "asset.json needs meta entries scanArea (\"2x2 m\") and height (\"0.05 m\")")
    return float(m.group(1)) * UNITS[m.group(2) or "m"]


@dataclass(frozen=True)
class ScanInfo:
    name: str
    path: Path
    files: dict                 # channel -> Path
    size_m: tuple               # (width, height) in metres the image covers
    height_m: float             # metres from the lowest to the highest point of the height map
    pixels: tuple               # (w, h) of the albedo image
    stamp: tuple                # (file, mtime_ns, bytes) of every file: the cache key part
    height_from: str = "normal map"   # what height_m was read from: "height.json", "normal map" or "asset.json"

    def describe(self) -> dict:
        return {"name": self.name, "size_m": list(self.size_m), "height_m": self.height_m, "height_from": self.height_from,
                "pixels": list(self.pixels), "texel_mm": round(1000 * self.size_m[0] / self.pixels[0], 4)}


def _check_name(name) -> None:
    if not isinstance(name, str) or not name:
        raise ScanError("E219", "scan(): the set name must be a non-empty folder name",
                        'write scan("Brick_Modern_vhjmeaf")')
    if os.path.isabs(name) or "/" in name or "\\" in name or name in (".", "..") \
            or ".." in name.split(os.sep) or "\x00" in name or not _NAME_RE.match(name):
        raise ScanError("E219", f"scan(): {name!r} is not a plain set name",
                        "give the folder name of a set under the scan root, not a path "
                        f"(set {ROOT_ENV} or --scan-root to use another root)",
                        {"name": name})


def _inside(p: Path, root_real: Path) -> bool:
    try:
        p.resolve(strict=True).relative_to(root_real)
        return True
    except (ValueError, OSError):
        return False


def resolve(name: str, root: Path | None = None) -> ScanInfo:
    """Validate a set name and read its size metadata. Raises ScanError (E218, E219, E220)."""
    _check_name(name)
    root = Path(root) if root is not None else scan_root()
    if not root.is_dir():
        raise ScanError("E218", f"scan(): the scan root {root} does not exist",
                        f"import sets with scripts/import_megascans.py, or point {ROOT_ENV} / --scan-root "
                        "at a folder of sets", {"name": name, "root": str(root)})
    root_real = root.resolve()
    folder = root / name
    if not folder.is_dir():
        sets = list_sets(root)
        sug = suggestions(name, sets)
        hint = (f"did you mean '{sug[0]}'? " if sug else "") + (
            f"{len(sets)} sets under {root}; `patina describe scan` lists them" if sets else
            f"no sets under {root}")
        raise ScanError("E218", f"scan(): no set named {name!r}", hint,
                        {"name": name, "suggestions": sug, "root": str(root)})
    if not _inside(folder, root_real):
        raise ScanError("E219", f"scan(): set {name!r} points outside the scan root",
                        "the set folder is a link to somewhere else; copy or import the set into the root",
                        {"name": name})
    files = {}
    for ch, fn in FILES.items():
        f = folder / fn
        if not f.is_file():
            have = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in (".png", ".json"))
            raise ScanError("E220", f"scan(): set {name!r} has no {fn}",
                            f"a set needs {', '.join(FILES.values())} and {META_FILE}; this one has "
                            + (", ".join(have) or "nothing"), {"name": name, "missing": fn})
        if not _inside(f, root_real):
            raise ScanError("E219", f"scan(): {name}/{fn} points outside the scan root", None,
                            {"name": name, "file": fn})
        files[ch] = f
    meta_path = folder / META_FILE
    if not meta_path.is_file() or not _inside(meta_path, root_real):
        raise ScanError("E220", f"scan(): set {name!r} has no {META_FILE} (its physical size)",
                        "the Megascans json of the set, renamed asset.json; scripts/import_megascans.py "
                        "writes it", {"name": name, "missing": META_FILE})
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        m = meta.get("meta")
        mm = {e.get("key"): e.get("value") for e in m} if isinstance(m, list) else dict(m or {})
        area = str(mm["scanArea"])
        height = mm["height"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise ScanError("E220", f"scan(): set {name!r}: {META_FILE} has no usable scanArea/height ({e})",
                        "asset.json needs meta entries scanArea (\"2x2 m\") and height (\"0.05 m\")",
                        {"name": name}) from None
    unit = ""
    um = re.search(r"(mm|cm|m)\s*$", area)
    if um:
        unit = um.group(1)
        area = area[:um.start()]
    parts = [p.strip() for p in area.lower().split("x")]
    if len(parts) != 2:
        raise ScanError("E220", f"scan(): set {name!r}: scanArea {mm['scanArea']!r} is not W x H",
                        "asset.json meta scanArea looks like \"2x2 m\"", {"name": name})
    size = tuple(_parse_metres(p + (unit or "m"), "scanArea", meta_path) for p in parts)
    height_m = _parse_metres(height, "height", meta_path)
    if min(size) <= 0 or height_m < 0:
        raise ScanError("E220", f"scan(): set {name!r}: size {size} m or height {height_m} m is not positive",
                        None, {"name": name})
    from PIL import Image

    try:
        with Image.open(files["albedo"]) as im:
            pixels = tuple(im.size)
    except OSError as e:
        raise ScanError("E220", f"scan(): {name}/{FILES['albedo']} cannot be read ({e})", None,
                        {"name": name}) from None
    fitted = folder / HEIGHT_FILE
    extra = [meta_path]
    for f in (folder / HEIGHT_MAP, fitted):
        if f.is_file():
            if not _inside(f, root_real):
                raise ScanError("E219", f"scan(): {name}/{f.name} points outside the scan root", None,
                                {"name": name, "file": f.name})
            if f is fitted:
                extra.append(f)
            else:
                files["displacement"] = f
    stamp = []
    for f in sorted(list(files.values()) + extra):
        st = f.stat()
        stamp.append((f.name, st.st_mtime_ns, st.st_size))
    stamp = tuple(stamp)
    source = "asset.json"
    if fitted in extra:
        try:
            height_m, source = float(json.loads(fitted.read_text(encoding="utf-8"))["depth_m"]), HEIGHT_FILE
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise ScanError("E220", f"scan(): {name}/{HEIGHT_FILE} has no usable depth_m ({e})",
                            "delete the file and run scripts/import_megascans.py again, or write {\"depth_m\": 0.03}",
                            {"name": name}) from None
        if not 0 <= height_m < math.inf:
            raise ScanError("E220", f"scan(): {name}/{HEIGHT_FILE}: depth_m {height_m:g} is not a depth", None, {"name": name})
    else:
        deep = _depth_from_normals(files, size, (str(folder), stamp))
        if deep:
            height_m, source = deep, "normal map"
    return ScanInfo(name, folder, files, size, height_m, pixels, stamp, source)


_DEPTHS: dict = {}        # (folder, stamp) -> metres, for sets without height.json


def _depth_from_normals(files: dict, size, key) -> float:
    """Metres between the lowest and the highest point of a set, 0 when its normal map shows another relief."""
    if key not in _DEPTHS:
        d, n = _load(files["displacement"], "gray"), _load(files["normal"], "rgb")
        _DEPTHS[key] = 0.0 if d.shape != n.shape[:2] else fit_depth_m(d, n, size)[0]
    return _DEPTHS[key]


def fit_depth_m(disp: np.ndarray, normal_rgb: np.ndarray, size) -> tuple[float, float]:
    """(metres from the lowest to the highest point, agreement) from a height map (any numbers) and the normal map (0..1 RGB)
    of a set that covers size metres; the direction of green is the one that fits. (0, 0): the maps show different reliefs."""
    from patina.tex import height_fit

    k, r = max((height_fit.scale(disp, decode_normal(normal_rgb, y), size) for y in NORMAL_Y), key=lambda x: x[1])
    return k * float(disp.max() - disp.min()), r


# --------------------------------------------------------------------------- layout and units


@dataclass(frozen=True)
class Layout:
    repeat: tuple        # (rx, ry) whole copies across the tile
    rotate: int          # clockwise degrees, a quarter turn
    tile_m: tuple        # (x, y) metres the tile covers
    unit_m: float
    relief: float        # one height unit as a fraction of the tile width
    depth: float         # the scan's height range in height units
    stretched: bool      # the tile's x and y metres differ (repeat that does not keep the aspect)


def _rotated_size(size_m, rotate):
    return (size_m[1], size_m[0]) if rotate in (90, 270) else tuple(size_m)


def default_repeat(size_m, rotate=0) -> tuple:
    """The smallest whole repeats that keep the scan's aspect: (1, 1) for a square set, (2, 1) for
    one 2 m wide and 4 m tall."""
    w, h = _rotated_size(size_m, rotate)
    if abs(w - h) <= 1e-9 * max(w, h):
        return (1, 1)
    # work in tenths of a millimetre so 0.5 x 2 m and similar have an exact least common multiple
    q = 1e4
    wi, hi = round(w * q), round(h * q)
    lcm = wi * hi // math.gcd(wi, hi)
    rx, ry = lcm // wi, lcm // hi
    if rx > REPEAT_MAX or ry > REPEAT_MAX:
        return (1, 1)
    return (int(rx), int(ry))


def repeat_for_tile(size_m, rotate, tile_m) -> tuple:
    """Repeats for a tile of tile_m metres; ScanError E205 when the scan does not fit a whole
    number of times."""
    w, h = _rotated_size(size_m, rotate)
    out = []
    for s in (w, h):
        r = tile_m / s
        k = round(r)
        if k < 1 or abs(r - k) > 1e-3 * max(1.0, r) or k > REPEAT_MAX:
            lo = max(1, math.floor(r))
            near = sorted({lo, lo + 1})
            raise ScanError("E205", f"scan(): tile={tile_m:g} m does not hold the {w:g} x {h:g} m scan a whole "
                            f"number of times ({r:.3g} copies)",
                            "use tile=" + " or ".join(f"{k2 * s:g}" for k2 in near) + ", or repeat=(x, y)",
                            {"param": "tile", "value": tile_m})
        out.append(int(k))
    return tuple(out)


def layout(info_size_m, height_m, *, repeat=None, tile=None, rotate=0, unit="cm") -> Layout:
    rotate = int(rotate)
    if repeat is None:
        rep = repeat_for_tile(info_size_m, rotate, float(tile)) if tile is not None \
            else default_repeat(info_size_m, rotate)
    else:
        rep = (int(repeat[0]), int(repeat[1]))
    w, h = _rotated_size(info_size_m, rotate)
    tile_m = (rep[0] * w, rep[1] * h)
    unit_m = UNITS[unit]
    return Layout(rep, rotate, tile_m, unit_m, unit_m / tile_m[0], height_m / unit_m,
                  abs(tile_m[0] - tile_m[1]) > 1e-3 * max(tile_m))


# --------------------------------------------------------------------------- decoding and pyramids


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _load(path: Path, want: str) -> np.ndarray:
    """An image as float32 0..1: ``want`` "rgb" (h, w, 3) or "gray" (h, w). 8- and 16-bit."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            im.load()
            mode = im.mode
            if mode in ("I;16", "I;16B", "I;16L", "I"):
                a = np.asarray(im, dtype=np.float64) / 65535.0
            else:
                if mode not in ("L", "RGB"):
                    im = im.convert("RGB" if want == "rgb" else "L")
                a = np.asarray(im, dtype=np.float64) / 255.0
    except OSError as e:
        raise ScanError("E220", f"scan(): {path.parent.name}/{path.name} cannot be read ({e})", None,
                        {"name": path.parent.name}) from None
    if want == "rgb":
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, axis=-1)
        return np.ascontiguousarray(a[..., :3], dtype=np.float32)
    if a.ndim == 3:
        a = a[..., 0]
    return np.ascontiguousarray(a, dtype=np.float32)


def _unit_range(a: np.ndarray) -> np.ndarray:
    lo, hi = float(a.min()), float(a.max())
    return (a - np.float32(lo)) / np.float32(hi - lo) if hi > lo else np.zeros_like(a)


def _half(a: np.ndarray) -> np.ndarray:
    """One mip step: half the size with Pillow's antialiased bicubic over the wrapped image (a
    2 x 2 box would fold fine detail near the source's Nyquist frequency down to near zero, where
    no later filter can remove it). Any number of trailing channels."""
    from PIL import Image

    h, w = a.shape[:2]
    pad = 6
    size = (max(1, (w + 1) // 2), max(1, (h + 1) // 2))
    chans = [a] if a.ndim == 2 else [a[..., i] for i in range(a.shape[2])]
    out = []
    for c in chans:
        wrapped = np.pad(np.ascontiguousarray(c, dtype=np.float32), pad, mode="wrap")
        im = Image.fromarray(wrapped, "F").resize(size, Image.Resampling.BICUBIC,
                                                  box=(pad, pad, pad + w, pad + h))
        out.append(np.asarray(im, dtype=np.float32))
    return out[0] if a.ndim == 2 else np.stack(out, axis=-1)


def _pyramid(a: np.ndarray) -> list:
    levels = []
    while max(a.shape[:2]) > LEVEL0_MAX:
        a = _half(a)
    levels.append(a)
    while min(a.shape[:2]) > 1:
        a = _half(a)
        levels.append(a)
    return levels


def decode_normal(rgb: np.ndarray, normal_y: str) -> np.ndarray:
    """A normal map (0..1 RGB) -> unit vectors, DirectX convention (+y down the image)."""
    n = rgb.astype(np.float32) * np.float32(2.0) - np.float32(1.0)
    if normal_y == "gl":
        n[..., 1] = -n[..., 1]
    ln = np.sqrt((n * n).sum(-1, keepdims=True))
    return np.where(ln > 1e-6, n / np.maximum(ln, np.float32(1e-6)), np.array([0, 0, 1], np.float32)).astype(np.float32)


def normal_to_slope(n: np.ndarray) -> np.ndarray:
    """Filtered normal vectors (DirectX, not unit) -> physical slopes (dh/dx, dh/dy), +y down:
    n = normalize(-sx, -sy, 1)."""
    ln = np.sqrt((n * n).sum(-1))
    nz = np.maximum(n[..., 2] / np.maximum(ln, np.float32(1e-12)), np.float32(NZ_MIN)) * ln
    return np.stack([-n[..., 0] / nz, -n[..., 1] / nz], axis=-1).astype(np.float32)


@dataclass
class Pyramids:
    planes: dict          # plane -> list of levels (finest first)
    nbytes: int


# --------------------------------------------------------------------------- cache


class _LRU:
    """Byte-bounded LRU of decoded pyramids and sampled results; thread safe."""

    def __init__(self):
        self.lock = threading.RLock()
        self.items: OrderedDict = OrderedDict()
        self.bytes = 0
        self.hits = 0
        self.misses = 0

    @property
    def budget(self) -> int:
        try:
            mb = float(os.environ.get(CACHE_ENV, DEFAULT_CACHE_MB))
        except ValueError:
            mb = DEFAULT_CACHE_MB
        return int(max(0.0, mb) * (1 << 20))

    def get(self, key):
        with self.lock:
            hit = self.items.get(key)
            if hit is None:
                self.misses += 1
                return None
            self.items.move_to_end(key)
            self.hits += 1
            return hit[0]

    def put(self, key, value, nbytes: int):
        with self.lock:
            if key in self.items:
                self.bytes -= self.items.pop(key)[1]
            if nbytes > self.budget:
                return
            self.items[key] = (value, nbytes)
            self.bytes += nbytes
            while self.bytes > self.budget and self.items:
                _, (_, b) = self.items.popitem(last=False)
                self.bytes -= b

    def clear(self):
        with self.lock:
            self.items.clear()
            self.bytes = 0
            self.hits = self.misses = 0

    def info(self) -> dict:
        with self.lock:
            return {"entries": len(self.items), "bytes": self.bytes, "budget": self.budget,
                    "hits": self.hits, "misses": self.misses}


CACHE = _LRU()


def pyramids(info: ScanInfo, normal_y: str = "gl") -> Pyramids:
    """The decoded planes of a set and their mip levels (cached): albedo (linear RGB), roughness,
    ao, disp (0 lowest, 1 highest point) and normal (vectors, DirectX; filtered, not renormalised)."""
    key = ("pyr", str(info.path), info.stamp, normal_y)
    hit = CACHE.get(key)
    if hit is not None:
        return hit
    planes = {
        "albedo": _pyramid(srgb_to_linear(_load(info.files["albedo"], "rgb"))),
        "roughness": _pyramid(_load(info.files["roughness"], "gray")),
        "ao": _pyramid(_load(info.files["ao"], "gray")),
        "disp": _pyramid(_unit_range(_load(info.files["displacement"], "gray"))),
        "normal": _pyramid(decode_normal(_load(info.files["normal"], "rgb"), normal_y)),
    }
    shapes = {p: lv[0].shape[:2] for p, lv in planes.items()}
    if len(set(shapes.values())) != 1:
        raise ScanError("E220", f"scan(): the maps of set {info.name!r} differ in size: "
                        + ", ".join(f"{p} {s[1]}x{s[0]}" for p, s in shapes.items()),
                        "every map of a set must have the same pixel size", {"name": info.name})
    nbytes = sum(int(a.nbytes) for lv in planes.values() for a in lv)
    pyr = Pyramids(planes, nbytes)
    CACHE.put(key, pyr, nbytes)
    return pyr


# --------------------------------------------------------------------------- sampling


def _rot(a: np.ndarray, k: int) -> np.ndarray:
    """k clockwise quarter turns of an image (trailing channels kept)."""
    return np.ascontiguousarray(np.rot90(a, -k, axes=(0, 1))) if k % 4 else a


def _rot_vec(s: np.ndarray, k: int) -> np.ndarray:
    """Turn a field of vectors in image axes (x right, y down; slopes or normals, extra components
    kept) k clockwise quarter turns: positions and vectors. One turn: (x, y) -> (-y, x)."""
    s = _rot(s, k)
    for _ in range(k % 4):
        s = np.concatenate([-s[..., 1:2], s[..., 0:1], s[..., 2:]], axis=-1)
    return np.ascontiguousarray(s, dtype=np.float32)


def resample(a: np.ndarray, n: int, repeat=(1, 1), offset=(0.0, 0.0)) -> np.ndarray:
    """One wrapped, filtered resampling of a tileable image to n x n: ``repeat`` copies across the
    tile, moved by ``offset`` tile fractions (+x right, +y down). Pillow's bicubic with its support
    widened by the reduction factor (antialiased); the source is tiled around the region it reads,
    so the border filters across the wrap. Trailing channels are resampled one by one."""
    from PIL import Image

    if a.ndim == 3:
        return np.stack([resample(a[..., i], n, repeat, offset) for i in range(a.shape[2])], axis=-1)
    h, w = a.shape
    span_x, span_y = repeat[0] * w, repeat[1] * h
    x0, y0 = -float(offset[0]) * span_x, -float(offset[1]) * span_y
    fx, fy = span_x / n, span_y / n
    px = int(math.ceil(2.0 * max(fx, 1.0))) + 2
    py = int(math.ceil(2.0 * max(fy, 1.0))) + 2
    ix0, iy0 = math.floor(x0) - px, math.floor(y0) - py
    ix = np.arange(ix0, math.ceil(x0 + span_x) + px) % w
    iy = np.arange(iy0, math.ceil(y0 + span_y) + py) % h
    tiled = np.ascontiguousarray(a[np.ix_(iy, ix)], dtype=np.float32)
    box = (x0 - ix0, y0 - iy0, x0 - ix0 + span_x, y0 - iy0 + span_y)
    im = Image.fromarray(tiled, "F").resize((n, n), Image.Resampling.BICUBIC, box=box)
    return np.asarray(im, dtype=np.float32)


def _pick_level(shapes: list, n: int, repeat) -> int:
    """The coarsest level (shapes: (w, h) per level, finest first) that keeps at least FILTER_HEADROOM
    source texels per output texel on both axes (or level 0 when the source has fewer). The
    antialiased bicubic does the last 4x to 8x of the reduction from a level that still holds the
    detail, so nothing is folded into visible frequencies on the way."""
    lv = 0
    while lv + 1 < len(shapes):
        w, h = shapes[lv + 1]
        if min(repeat[0] * w, repeat[1] * h) < FILTER_HEADROOM * n:
            break
        lv += 1
    return lv


def height_slope(h: np.ndarray):
    from patina.tex.reference.normal_from_height import slope

    return slope(h)


def sample(info: ScanInfo, n: int, *, repeat, rotate=0, offset=(0.0, 0.0), unit="cm",
           normal_y="gl", outputs=None, shrink: int = 1) -> tuple[dict, list]:
    """The scan's channels at n x n: {output: (array, field type)} and warnings (W290). ``shrink``: the render is
    supersampled, its result has n / shrink texels. A source with fewer texels than the render is then enlarged so that
    the average over each texel of the result is what sampling at that size gives; enlarging and averaging alone would
    soften a scan shown at its own resolution."""
    outputs = list(OUTPUTS) if outputs is None else [o for o in OUTPUTS if o in set(outputs)]
    k = (int(rotate) // 90) % 4
    lay = layout(info.size_m, info.height_m, repeat=repeat, rotate=rotate, unit=unit)
    key = ("smp", str(info.path), info.stamp, normal_y, n, lay.repeat, k,
           (float(offset[0]), float(offset[1])), unit, tuple(outputs), shrink)
    hit = CACHE.get(key)
    if hit is not None:
        return hit
    pyr = pyramids(info, normal_y)
    need = set(outputs)
    planes_needed = set()
    if need & {"albedo"}:
        planes_needed.add("albedo")
    if "roughness" in need:
        planes_needed.add("roughness")
    if "ao" in need:
        planes_needed.add("ao")
    if need & {"height", "detail"}:
        planes_needed.add("disp")
    if need & {"normal", "normal_x", "normal_y", "normal_z", "detail"}:
        planes_needed.add("normal")
    def wh(a):   # (w, h) after the rotation
        return (a.shape[1], a.shape[0]) if k % 2 == 0 else (a.shape[0], a.shape[1])
    shapes = [wh(a) for a in pyr.planes["disp"]]
    lvl = _pick_level(shapes, n, lay.repeat)
    enlarged = n > min(lay.repeat[0] * shapes[0][0], lay.repeat[1] * shapes[0][1])
    res = {}
    for p in sorted(planes_needed):
        src = pyr.planes[p][lvl]
        turn = _rot_vec if p == "normal" else _rot
        a = resample(turn(src, k), n, lay.repeat, offset)
        if shrink > 1 and enlarged:
            m = n // shrink
            fine = resample(turn(pyr.planes[p][_pick_level(shapes, m, lay.repeat)], k), m, lay.repeat, offset)
            off = fine - a.reshape(m, shrink, m, shrink, *a.shape[2:]).mean(axis=(1, 3), dtype=a.dtype)
            a = a + off.repeat(shrink, 0).repeat(shrink, 1)
        res[p] = a
    out = {}
    f32 = np.float32
    if "albedo" in need:
        a = np.maximum(res["albedo"], 0.0)
        out["albedo"] = (np.concatenate([a, np.ones(a.shape[:2] + (1,), f32)], axis=-1).astype(f32), "Color")
    if "roughness" in need:
        out["roughness"] = (np.clip(res["roughness"], 0.0, 1.0).astype(f32), "Gray")
    if "ao" in need:
        out["ao"] = (np.clip(res["ao"], 0.0, 1.0).astype(f32), "Gray")
    H = None
    if "disp" in res:
        H = (res["disp"] * f32(info.height_m / lay.unit_m)).astype(f32)
        if "height" in need:
            out["height"] = (H, "Gray")
    if "normal" in res:
        s = normal_to_slope(res["normal"])
        # gradients in height units per tile width (x) / tile height (y)
        gsx = s[..., 0] * f32(lay.tile_m[0] / lay.unit_m)
        gsy = s[..., 1] * f32(lay.tile_m[1] / lay.unit_m)
        r = f32(lay.relief)
        nx, ny = -r * gsx, -r * gsy
        inv = f32(1.0) / np.sqrt(nx * nx + ny * ny + f32(1.0))
        nx, ny, nz = nx * inv, ny * inv, inv
        if "normal" in need:
            out["normal"] = (np.stack([nx, ny, nz, np.zeros_like(nx)], axis=-1).astype(f32), "Vec3")
        for o, v in (("normal_x", nx), ("normal_y", ny), ("normal_z", nz)):
            if o in need:
                out[o] = (v.astype(f32), "Gray")
        if "detail" in need:
            gx, gy = height_slope(H)
            nn = f32(n)
            out["detail"] = (np.stack([gsx - gx * nn, gsy - gy * nn], axis=-1).astype(f32), "Vec2")
    warns = []
    w0, h0 = shapes[0]
    mag = n // shrink / min(lay.repeat[0] * w0, lay.repeat[1] * h0)
    if mag > MAGNIFY_WARN:
        warns.append({"code": "W290", "severity": "warning",
                      "message": f"scan {info.name!r} is shown at {mag:.1f} render texels per scan texel "
                                 f"({n // shrink} px for {lay.repeat[0]} x {w0} source texels), so it looks soft",
                      "hint": "render smaller, repeat the scan more often, or import the set at a higher "
                              "resolution (scripts/import_megascans.py --res)",
                      "data": {"set": info.name, "magnification": round(mag, 3)}})
    result = (out, warns)
    CACHE.put(key, result, sum(int(a.nbytes) for a, _ in out.values()))
    return result


# --------------------------------------------------------------------------- the evaluator hook


def has_scans(doc: dict) -> bool:
    return any(isinstance(r, dict) and r.get("type") == SCAN_TYPE for r in doc.get("nodes", []) or ())


def _check_params(p: dict) -> dict:
    """IR params of a scan record, checked (E205/E216 as ScanError)."""
    def bad(msg):
        raise ScanError("E205", f"scan: {msg}")
    name = p.get("set")
    rep = p.get("repeat")
    if not (isinstance(rep, list) and len(rep) == 2 and all(isinstance(v, int) and not isinstance(v, bool)
                                                            and 1 <= v <= REPEAT_MAX for v in rep)):
        bad(f"repeat {rep!r} is not two whole numbers from 1 to {REPEAT_MAX}")
    rot = p.get("rotate", 0)
    if rot not in ROTATIONS or isinstance(rot, bool):
        bad(f"rotate {rot!r} is not one of {list(ROTATIONS)}")
    off = p.get("offset", [0.0, 0.0])
    if not (isinstance(off, list) and len(off) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                            and -1.0 <= v <= 1.0 for v in off)):
        bad(f"offset {off!r} is not two numbers from -1 to 1")
    unit = p.get("unit", "cm")
    if unit not in UNITS:
        bad(f"unit {unit!r} is not one of {list(UNITS)}")
    ny = p.get("normal_y", "gl")
    if ny not in NORMAL_Y:
        bad(f"normal_y {ny!r} is not one of {list(NORMAL_Y)}")
    return {"set": name, "repeat": tuple(rep), "rotate": int(rot), "offset": (float(off[0]), float(off[1])),
            "unit": unit, "normal_y": ny}


def _used_outputs(doc: dict, nid: str) -> set:
    """The outputs of node nid the document reads (inputs, outputs, names)."""
    used = set()

    def see(ref):
        if not isinstance(ref, str):
            return
        a, dot, out = ref.partition(".")
        if a == nid:
            used.add(out if dot else "albedo")
    for r in doc.get("nodes", []):
        for ref in (r.get("inputs") or {}).values():
            see(ref)
    for ref in list((doc.get("outputs") or {}).values()) + list((doc.get("names") or {}).values()):
        see(ref)
    return used


def prepare_document(doc: dict, size, feeds: dict | None = None, *, requested=None, shrink: int = 1):
    """Turn every ``scan`` record into an upload. Returns (doc, feeds, warnings); the document is a
    shallow copy when anything changed. ``requested`` (output names or references) adds outputs
    asked for by reference (``n3.normal``). ``shrink``: see ``sample``. Raises ScanError with ``.node`` set."""
    if not has_scans(doc):
        return doc, feeds, []
    n = int(size[0])
    feeds = dict(feeds or {})
    nodes = []
    warns = []
    root = scan_root()
    for rec in doc.get("nodes", []):
        if rec.get("type") != SCAN_TYPE:
            nodes.append(rec)
            continue
        nid = rec["id"]
        try:
            p = _check_params(rec.get("params") or {})
            info = resolve(p["set"], root)
            used = _used_outputs(doc, nid)
            for r in requested or ():
                a, dot, out = str(r).partition(".")
                if a == nid:
                    used.add(out if dot else "albedo")
            used = {u for u in used if u in OUTPUTS} or {"albedo"}
            arrays, w = sample(info, n, repeat=p["repeat"], rotate=p["rotate"], offset=p["offset"],
                               unit=p["unit"], normal_y=p["normal_y"], outputs=used, shrink=shrink)
        except ScanError as e:
            e.node = nid
            raise
        feeds[nid] = dict(arrays)
        for x in w:
            x = dict(x)
            x["node"] = nid
            warns.append(x)
        nodes.append({"id": nid, "type": "__feed__", "params": {}, "inputs": {}})
    out = dict(doc)
    out["nodes"] = nodes
    return out, feeds, warns


# --------------------------------------------------------------------------- synthetic sets (tests, docs)


def write_synthetic_scan(folder: Path, *, size: int = 256, area=(1.0, 1.0), height_m: float = 0.02, stated_m: float | None = None,
                         grey=(0.0, 1.0), normal_y: str = "gl", bits: int = 8, detail: float = 1.0, seed: int = 7) -> Path:
    """Write a small made-up scan set (no real scan data): a brick-like relief with mortar grooves
    and fine pitting, its albedo, roughness, ao, displacement and a normal map that holds the fine
    detail more strongly than the displacement (as real scans do). height_m: from the lowest to the highest point;
    stated_m: what asset.json says instead; grey: the part of 0..1 the displacement uses. Deterministic. Returns folder."""
    from PIL import Image

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    u, v = (x + 0.5) / size, (y + 0.5) / size
    rows = 4
    row = np.floor(v * rows)
    uu = (u * 2 + 0.5 * (row % 2)) % 1.0
    vv = (v * rows) % 1.0
    edge = np.minimum(np.minimum(uu, 1 - uu) * 2 * 2, np.minimum(vv, 1 - vv) * 2)  # 0 at joints
    brick = np.clip(edge / 0.12, 0, 1) ** 0.5
    rng = np.random.default_rng(seed)
    k = rng.normal(size=(8, 2)) * 1.0
    fine = np.zeros_like(u)
    for i in range(8):
        fx, fy = int(8 + 3 * i), int(5 + 4 * i)
        fine += np.sin(2 * np.pi * (fx * u + fy * v) + k[i, 0]) * (0.5 / (1 + i))
    hgt = 0.75 * brick + 0.08 * (fine / np.abs(fine).max())
    disp = (hgt - hgt.min()) / (hgt.max() - hgt.min())
    true = disp + detail * 0.06 * np.sin(2 * np.pi * (31 * u + 17 * v))   # detail the disp lacks
    hm = true * height_m
    W, Hh = area
    gx = (np.roll(hm, -1, 1) - np.roll(hm, 1, 1)) / (2 * W / size)
    gy = (np.roll(hm, -1, 0) - np.roll(hm, 1, 0)) / (2 * Hh / size)
    nv = np.stack([-gx, -gy if normal_y == "dx" else gy, np.ones_like(gx)], axis=-1)
    nv /= np.linalg.norm(nv, axis=-1, keepdims=True)
    lum = 0.25 + 0.35 * brick + 0.05 * fine
    albedo = np.stack([lum * 1.15, lum * 0.8, lum * 0.65], axis=-1)
    rough = 0.55 + 0.35 * (1 - brick)
    ao = 0.55 + 0.45 * brick

    def save(a, name, rgb=False):
        a = np.clip(a, 0, 1)
        if bits == 16 and not rgb:
            Image.fromarray((a * 65535 + 0.5).astype(np.uint16)).save(folder / name)
        else:
            Image.fromarray((a * 255 + 0.5).astype(np.uint8), "RGB" if rgb else "L").save(folder / name)
    save(albedo, "albedo.png", True)
    save(nv * 0.5 + 0.5, "normal.png", True)
    save(grey[0] + (grey[1] - grey[0]) * disp, "displacement.png")
    save(rough, "roughness.png")
    save(ao, "ao.png")
    meta = {"name": "synthetic test scan", "meta": [
        {"key": "scanArea", "name": "Scan Area", "value": f"{W:g}x{Hh:g} m"},
        {"key": "height", "name": "Height", "value": f"{height_m if stated_m is None else stated_m:g} m"},
        {"key": "tileable", "name": "Tileable", "value": True}]}
    (folder / META_FILE).write_text(json.dumps(meta, indent=2) + "\n")
    (folder / "import.json").write_text(json.dumps({"resolution": size, "maps": sorted(FILES),
                                                    "synthetic": True}, indent=2) + "\n")
    return folder
