"""The frozen-mesh format (internals 6): load, validate, save.

A frozen mesh is the only geometry the rest of the pipeline sees: the xatlas pack, the UV-space
raster, the AO bake and the USD export all use exactly these triangles. It is a set of numpy arrays
plus a small JSON header, stored in one uncompressed ``.npz``; the header is the JSON string under
the key ``header`` (a 0-d unicode array, so ``np.load(..., allow_pickle=False)`` reads it).

| Array              | dtype   | shape | Meaning
|--------------------|---------|-------|---------------------------------------------------------
| ``position``       | float32 | V x 3 | metres, right-handed, +Z up
| ``normal``         | float32 | V x 3 | unit corner normals (split vertices)
| ``triangles``      | uint32  | T x 3 | counter-clockwise seen from outside
| ``tri_part``       | uint32  | T     | index into ``header["parts"]``
| ``tri_material``   | uint32  | T     | index into ``header["materials"]``
| ``sharp_segments`` | float32 | E x 6 | sharp edge endpoints
| ``sharp_convex``   | uint32  | E     | 1 convex, 0 concave
| ``sharp_part``     | uint32  | E     | part id of the edge
| ``sharp_normals``  | float32 | E x 6 | the two adjacent face normals
| ``sharp_group``    | uint32  | E     | optional: bevel-strip group
| ``uv``             | float32 | V x 2 | after the atlas pack; USD convention (origin bottom-left, v up)
| ``xref``           | uint32  | V     | after the pack: the pre-pack vertex each vertex came from
| ``tri_island``     | uint32  | T     | after the pack: 1-based island (xatlas chart); 0 = no UV space (zero area)

``load`` checks everything and raises ``FrozenMeshError`` carrying internals 8.2 diagnostics (E430
malformed, E431 winding) that name the array, the first bad rows and what was expected. Warnings
(W430 degenerate triangles) are kept on ``FrozenMesh.warnings``.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np

from patina.core.diagnostics import Diagnostic

FORMAT_VERSION = 1   # header["frozen_mesh"]

REQUIRED = ("position", "normal", "triangles", "tri_part", "tri_material")
SHARP = ("sharp_segments", "sharp_convex", "sharp_part", "sharp_normals")
OPTIONAL = ("sharp_group", "uv", "xref", "tri_island")
ALL_ARRAYS = REQUIRED + SHARP + OPTIONAL

# name -> (kind: f float32 / u uint32, trailing shape, leading dimension)
SPEC: dict[str, tuple[str, tuple[int, ...], str]] = {
    "position": ("f", (3,), "V"),
    "normal": ("f", (3,), "V"),
    "triangles": ("u", (3,), "T"),
    "tri_part": ("u", (), "T"),
    "tri_material": ("u", (), "T"),
    "sharp_segments": ("f", (6,), "E"),
    "sharp_convex": ("u", (), "E"),
    "sharp_part": ("u", (), "E"),
    "sharp_normals": ("f", (6,), "E"),
    "sharp_group": ("u", (), "E"),
    "uv": ("f", (2,), "V"),
    "xref": ("u", (), "V"),
    "tri_island": ("u", (), "T"),
}
_DIM_SOURCE = {"V": "position", "T": "triangles", "E": "sharp_segments"}

HEADER_FIXED = {"units": "m", "up": "+Z", "handedness": "right", "winding": "ccw"}
NORMAL_TOL = 1e-3          # |len(n) - 1| allowed for a corner normal
DEGENERATE_AREA = 1e-12    # m^2: triangles below this are W430
MAX_LISTED = 5             # indices listed in a diagnostic


class FrozenMeshError(ValueError):
    """A frozen mesh failed validation. ``diagnostics`` holds every problem found (internals 8.2)."""

    def __init__(self, diagnostics: list[Diagnostic]):
        self.diagnostics = diagnostics
        errs = [d for d in diagnostics if d.is_error]
        super().__init__("; ".join(f"{d.code} {d.message}" for d in errs) or "invalid frozen mesh")


@dataclass
class FrozenMesh:
    position: np.ndarray
    normal: np.ndarray
    triangles: np.ndarray
    tri_part: np.ndarray
    tri_material: np.ndarray
    sharp_segments: np.ndarray
    sharp_convex: np.ndarray
    sharp_part: np.ndarray
    sharp_normals: np.ndarray
    header: dict
    sharp_group: np.ndarray | None = None
    uv: np.ndarray | None = None
    xref: np.ndarray | None = None
    tri_island: np.ndarray | None = None
    warnings: list[Diagnostic] = field(default_factory=list, repr=False, compare=False)

    @property
    def parts(self) -> list[str]:
        return list(self.header.get("parts", []))

    @property
    def materials(self) -> list[str]:
        return list(self.header.get("materials", []))

    @property
    def n_vertices(self) -> int:
        return int(self.position.shape[0])

    @property
    def n_triangles(self) -> int:
        return int(self.triangles.shape[0])

    @property
    def n_sharp(self) -> int:
        return int(self.sharp_segments.shape[0])

    @property
    def has_uv(self) -> bool:
        return self.uv is not None

    def arrays(self) -> dict[str, np.ndarray]:
        return {n: getattr(self, n) for n in ALL_ARRAYS if getattr(self, n) is not None}

    def triangle_areas(self) -> np.ndarray:
        """3D area of each triangle in m^2 (float64)."""
        p = self.position.astype(np.float64)[self.triangles]
        return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)

    def content_hash(self) -> str:
        """sha256 over the arrays (name, dtype, shape, bytes) and the canonical header."""
        h = hashlib.sha256()
        for name, a in sorted(self.arrays().items()):
            h.update(name.encode())
            h.update(str(a.dtype).encode())
            h.update(str(a.shape).encode())
            h.update(np.ascontiguousarray(a).tobytes())
        h.update(json.dumps(self.header, sort_keys=True, separators=(",", ":")).encode())
        return h.hexdigest()

    def _npz_arrays(self) -> dict:
        arrays = dict(self.arrays())
        arrays["header"] = np.array(json.dumps(self.header, sort_keys=True))
        return arrays

    def save(self, path: str | os.PathLike) -> None:
        """Write an uncompressed ``.npz`` atomically (tmp file in the same folder, then rename)."""
        path = os.fspath(path)
        tmp = f"{path}.tmp-{os.getpid()}"
        with open(tmp, "wb") as f:
            np.savez(f, **self._npz_arrays())
        os.replace(tmp, path)

# ------------------------------------------------------------------ validation


def _diag(code: str, message: str, hint: str | None = None, data: dict | None = None) -> Diagnostic:
    return Diagnostic(code=code, message=message, hint=hint, data=data)


def _first(idx) -> list[int]:
    return [int(i) for i in np.asarray(idx).reshape(-1)[:MAX_LISTED]]


def _coerce(name: str, a, diags: list[Diagnostic]):
    """Check dtype kind and shape, and convert to the contract dtype without losing values."""
    kind, tail, dim = SPEC[name]
    want_dtype = "float32" if kind == "f" else "uint32"
    try:
        a = np.asarray(a)
    except Exception as e:  # noqa: BLE001 - anything numpy refuses is malformed input
        diags.append(_diag("E430", f"frozen mesh: '{name}' is not an array ({e})"))
        return None
    if a.dtype.kind not in ("fiu" if kind == "f" else "fiub"):
        diags.append(_diag("E430", f"frozen mesh: '{name}' has dtype {a.dtype}, expected {want_dtype}"))
        return None
    if a.ndim != 1 + len(tail) or tuple(a.shape[1:]) != tail:
        want = " x ".join([dim, *map(str, tail)])
        diags.append(_diag("E430", f"frozen mesh: '{name}' has shape {a.shape}, expected {want} ({want_dtype})"))
        return None
    if kind == "f":
        bad = ~np.isfinite(a.astype(np.float64))
        if bad.any():
            rows = np.unique(np.nonzero(bad)[0])
            diags.append(_diag("E430", f"frozen mesh: '{name}' holds NaN or infinite values "
                               f"({len(rows)} rows, first {_first(rows)})",
                               data={"array": name, "rows": _first(rows)}))
            return None
        return np.ascontiguousarray(a, dtype=np.float32)
    if a.size and a.dtype.kind == "f" and (not np.all(np.isfinite(a)) or np.any(a != np.round(a))):
        diags.append(_diag("E430", f"frozen mesh: '{name}' holds non-integer values (dtype {a.dtype})",
                           hint="index and id arrays are uint32"))
        return None
    if a.size and (a.min() < 0 or a.max() > 0xFFFFFFFF):
        diags.append(_diag("E430", f"frozen mesh: '{name}' holds values outside 0..2^32-1",
                           data={"array": name, "min": int(a.min()), "max": int(a.max())}))
        return None
    return np.ascontiguousarray(a, dtype=np.uint32)


def _check_header(header, diags: list[Diagnostic]) -> dict:
    if header is None:
        return {}
    if not isinstance(header, dict):
        diags.append(_diag("E430", f"frozen mesh: the header is a {type(header).__name__}, not an object"))
        return {}
    for k, v in HEADER_FIXED.items():
        if k in header and header[k] != v:
            diags.append(_diag("E430", f"frozen mesh: header {k!r} is {header[k]!r}, expected {v!r}",
                               hint="patina's internal frame is metres, +Z up, right-handed, ccw"))
    fv = header.get("frozen_mesh", FORMAT_VERSION)
    if fv != FORMAT_VERSION:
        diags.append(_diag("E430", f"frozen mesh: format version {fv!r}, this patina reads "
                           f"{FORMAT_VERSION}", hint="rebuild the mesh with this patina"))
    for k in ("parts", "materials"):
        if k in header and (not isinstance(header[k], list)
                            or not all(isinstance(s, str) for s in header[k])):
            diags.append(_diag("E430", f"frozen mesh: header {k!r} is not a list of names"))
    return header


def _errors(diags) -> bool:
    return any(d.is_error for d in diags)


def validate(arrays: dict, header: dict | None = None) -> tuple[dict, list[Diagnostic]]:
    """Check a frozen mesh. Returns (converted arrays, diagnostics); partial on error."""
    diags: list[Diagnostic] = []
    header = _check_header(header, diags)
    unknown = sorted(set(arrays) - set(ALL_ARRAYS) - {"header"})
    if unknown:
        diags.append(_diag("E430", f"frozen mesh: unknown arrays {unknown}",
                           hint=f"known arrays: {list(ALL_ARRAYS)}"))
    missing = [n for n in REQUIRED if n not in arrays]
    if missing:
        diags.append(_diag("E430", f"frozen mesh: missing arrays {missing}",
                           hint=f"a frozen mesh needs {list(REQUIRED)} (internals 6)"))
    sharp_present = [n for n in SHARP if n in arrays]
    if sharp_present and len(sharp_present) != len(SHARP):
        diags.append(_diag("E430", "frozen mesh: the sharp-edge arrays come as a set; missing "
                           f"{[n for n in SHARP if n not in arrays]}"))
    out: dict[str, np.ndarray] = {}
    for name in ALL_ARRAYS:
        if name in arrays and arrays[name] is not None:
            a = _coerce(name, arrays[name], diags)
            if a is not None:
                out[name] = a
    if _errors(diags):
        return out, diags
    for name in SHARP:   # absent sharp arrays mean "no sharp edges"
        if name not in out:
            kind, tail, _ = SPEC[name]
            out[name] = np.zeros((0, *tail), np.float32 if kind == "f" else np.uint32)

    dims = {d: out[src].shape[0] for d, src in _DIM_SOURCE.items()}
    for name, a in out.items():
        d = SPEC[name][2]
        if a.shape[0] != dims[d]:
            diags.append(_diag("E430", f"frozen mesh: '{name}' has {a.shape[0]} rows, but {d} = {dims[d]} "
                               f"(rows of '{_DIM_SOURCE[d]}')"))
    if dims["V"] < 3 or dims["T"] < 1:
        diags.append(_diag("E430", f"frozen mesh: needs at least 3 vertices and 1 triangle "
                           f"(has V={dims['V']}, T={dims['T']})"))
    if _errors(diags):
        return out, diags

    tri = out["triangles"]
    bad = np.nonzero((tri >= dims["V"]).any(axis=1))[0]
    if len(bad):
        diags.append(_diag("E430", f"frozen mesh: {len(bad)} triangles index past the {dims['V']} vertices "
                           f"(first {_first(bad)})", data={"triangles": _first(bad)}))
    rep = np.nonzero((tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 0] == tri[:, 2]))[0]
    if len(rep):
        diags.append(_diag("E430", f"frozen mesh: {len(rep)} triangles repeat a vertex index "
                           f"(first {_first(rep)})", data={"triangles": _first(rep)}))
    ln = np.linalg.norm(out["normal"].astype(np.float64), axis=1)
    badn = np.nonzero(np.abs(ln - 1.0) > NORMAL_TOL)[0]
    if len(badn):
        diags.append(_diag("E430", f"frozen mesh: {len(badn)} corner normals are not unit length "
                           f"(first vertices {_first(badn)}, lengths "
                           f"{[round(float(x), 4) for x in ln[badn[:3]]]})",
                           data={"vertices": _first(badn)}))
    sn = out["sharp_normals"].astype(np.float64).reshape(-1, 2, 3)
    if len(sn):
        bads = np.nonzero((np.abs(np.linalg.norm(sn, axis=2) - 1.0) > NORMAL_TOL).any(axis=1))[0]
        if len(bads):
            diags.append(_diag("E430", f"frozen mesh: {len(bads)} sharp edges have non-unit face normals "
                               f"(first {_first(bads)})"))
    if len(out["sharp_convex"]) and out["sharp_convex"].max() > 1:
        diags.append(_diag("E430", "frozen mesh: 'sharp_convex' must be 0 (concave) or 1 (convex)"))
    for name, key in (("tri_part", "parts"), ("tri_material", "materials"), ("sharp_part", "parts")):
        if key in header and len(out[name]):
            n = len(header[key])
            badi = np.nonzero(out[name] >= n)[0]
            if len(badi):
                diags.append(_diag("E430", f"frozen mesh: '{name}' has ids past the {n} names in "
                                   f"header {key!r} (first rows {_first(badi)})"))
    if ("uv" in out) != ("xref" in out):
        diags.append(_diag("E430", "frozen mesh: 'uv' and 'xref' come together (both are written by the "
                           "atlas pack)"))
    counts = header.get("counts")
    if isinstance(counts, dict):
        for k in ("T", "E") if "uv" in out else ("V", "T", "E"):   # the pack adds vertices
            if k in counts and counts[k] != dims[k]:
                diags.append(_diag("E430", f"frozen mesh: header counts.{k} = {counts[k]} but the arrays "
                                   f"have {dims[k]}"))
    if _errors(diags):
        return out, diags

    # winding: the geometric normal must agree with the corner normals (internals 6, ccw)
    p = out["position"].astype(np.float64)[tri]
    g = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    ok_area = np.linalg.norm(g, axis=1) > 2 * DEGENERATE_AREA
    nsum = out["normal"].astype(np.float64)[tri].sum(axis=1)
    flipped = np.nonzero(ok_area & ((g * nsum).sum(axis=1) < 0))[0]
    if len(flipped):
        diags.append(_diag("E431", f"frozen mesh: {len(flipped)} of {dims['T']} triangles are wound against "
                           f"their corner normals (first {_first(flipped)})",
                           hint="triangles are counter-clockwise seen from outside; the freeze step "
                                "or the normals are wrong",
                           data={"triangles": _first(flipped), "count": int(len(flipped))}))
    degen = np.nonzero(~ok_area)[0]
    if len(degen):
        diags.append(_diag("W430", f"frozen mesh: {len(degen)} triangles have (almost) zero area "
                           f"(first {_first(degen)}); they get no UV space and no texels",
                           data={"triangles": _first(degen), "count": int(len(degen))}))
    return out, diags


def _parse_header(raw) -> dict:
    try:
        text = raw if isinstance(raw, (str, bytes)) else np.asarray(raw).reshape(()).item()
        if isinstance(text, bytes):
            text = text.decode()
        h = json.loads(text)
    except Exception as e:  # noqa: BLE001
        raise FrozenMeshError([_diag("E430", f"frozen mesh: the 'header' entry is not JSON ({e})")]) from e
    if not isinstance(h, dict):
        raise FrozenMeshError([_diag("E430", "frozen mesh: the 'header' entry is not a JSON object")])
    return h


def from_arrays(arrays: dict, header: dict | None = None) -> FrozenMesh:
    """Build a validated ``FrozenMesh``. Raises ``FrozenMeshError`` on any E diagnostic."""
    arrays = dict(arrays)
    raw = arrays.pop("header", None)
    if header is None and raw is not None:
        header = _parse_header(raw)
    conv, diags = validate(arrays, header)
    if _errors(diags):
        raise FrozenMeshError(diags)
    m = FrozenMesh(header=dict(header or {}), **conv)
    m.warnings = [d for d in diags if not d.is_error]
    return m


def load(path: str | os.PathLike, header: dict | None = None) -> FrozenMesh:
    """Load and validate a frozen-mesh ``.npz``. A header given here wins over the file's."""
    path = os.fspath(path)
    try:
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
    except FileNotFoundError:
        raise FrozenMeshError([_diag("E430", f"frozen mesh: no file at {path}")]) from None
    except Exception as e:  # noqa: BLE001 - zip/npy errors of every kind
        raise FrozenMeshError([_diag("E430", f"frozen mesh: {path} is not a readable .npz ({e})")]) from e
    return from_arrays(arrays, header)
