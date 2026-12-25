"""The shared USDA writer for meshes (internals 9; docs/asset-export.md).

Text only (no pxr in the main venv). What a mesh prim carries, and why, from the Remix runtime's loader
(Remix Plus ``src/lssusd/usd_mesh_importer.cpp`` and ``src/dxvk/rtx_render/rtx_mod_usd.cpp``):

- ``points`` (``point3f[]``, the profile's units: the runtime ignores ``metersPerUnit``/``upAxis``),
  ``faceVertexCounts`` (all 3: patina exports its own frozen triangles, so the runtime's fan triangulation
  keeps them as they are) and ``faceVertexIndices`` (counter-clockwise seen from outside).
- ``normals`` (``normal3f[]``, the attribute, not ``primvars:normals``: the loader reads only the former) and
  ``primvars:st`` (``texCoord2f[]``, the first name the loader tries), both with an authored
  ``interpolation = "vertex"`` (an unauthored interpolation is ``constant`` and one value for the mesh).
- ``orientation = "rightHanded"`` always (unauthored means left-handed to the loader, which then flips the
  triangle winding), ``doubleSided`` always (authored, it overrides the game's cull mode),
  ``subdivisionScheme = "none"`` (the runtime does not subdivide; other tools would).
- One ``material:binding`` with ``MaterialBindingAPI`` applied, or ``GeomSubset`` children (``elementType
  "face"``, ``familyName "materialBind"``) that partition the faces, each with its own binding: the runtime
  makes one draw per subset and drops faces no subset holds.
- No tangents: the runtime derives the tangent frame per triangle from positions and UVs (``genTangSpace``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

HASH_RE = re.compile(r"^(?:mesh_)?([0-9A-Fa-f]{16})$")


def _num(x: float, digits: int) -> str:
    r = f"{float(x):.{digits}g}"
    if r == "-0":
        r = "0"
    return r


def _tuples(a: np.ndarray, digits: int, per_line: int, indent: str) -> str:
    rows = ["(" + ", ".join(_num(v, digits) for v in row) + ")" for row in np.asarray(a, np.float64)]
    return _wrap(rows, per_line, indent)


def _ints(a, per_line: int, indent: str) -> str:
    return _wrap([str(int(v)) for v in np.asarray(a).ravel()], per_line, indent)


def _wrap(items: list[str], per_line: int, indent: str) -> str:
    if len(items) <= per_line:
        return "[" + ", ".join(items) + "]"
    lines = [", ".join(items[i:i + per_line]) for i in range(0, len(items), per_line)]
    return "[\n" + ",\n".join(indent + "    " + ln for ln in lines) + "\n" + indent + "]"


def prim_name(name: str) -> str:
    """A USD identifier: letters, digits and underscores, not starting with a digit."""
    s = re.sub(r"[^A-Za-z0-9_]", "_", name) or "asset"
    return s if not s[0].isdigit() else "_" + s


def mesh_hash(value: str) -> str:
    """``mesh_<16 hex>`` or the 16 digits -> the upper-case digits. Raises ValueError."""
    m = HASH_RE.match(str(value).strip())
    if not m:
        raise ValueError(f"{value!r} is not a mesh hash (mesh_ and 16 hex digits)")
    return m.group(1).upper()


@dataclass
class Subset:
    name: str
    faces: np.ndarray                  # face (triangle) indices
    material: str | None = None        # absolute prim path in the asset's own namespace


@dataclass
class MeshData:
    """A triangle mesh in the profile's units, ready for USD: split vertices with per-vertex normals and UVs."""

    name: str
    points: np.ndarray                 # (V, 3) float
    normals: np.ndarray                # (V, 3) unit
    st: np.ndarray                     # (V, 2) USD convention (origin bottom-left, v up)
    triangles: np.ndarray              # (T, 3) counter-clockwise seen from outside
    material: str | None = None        # binding of the whole mesh (ignored for faces a subset binds)
    subsets: list[Subset] = field(default_factory=list)
    double_sided: bool = False
    orientation: str = "rightHanded"

    def extent(self) -> np.ndarray:
        p = np.asarray(self.points, np.float64)
        return np.stack([p.min(axis=0), p.max(axis=0)])


def check_mesh(m: MeshData) -> None:
    """Shape, range and partition checks; raises ValueError (a patina bug, not a user error)."""
    V = len(m.points)
    t = np.asarray(m.triangles)
    if t.ndim != 2 or t.shape[1] != 3 or len(t) == 0:
        raise ValueError("triangles must be (T, 3) and not empty")
    if np.asarray(m.normals).shape != (V, 3) or np.asarray(m.st).shape != (V, 2):
        raise ValueError("normals and st need one value per point")
    if t.min() < 0 or t.max() >= V:
        raise ValueError("a triangle index is out of range")
    for a in (m.points, m.normals, m.st):
        if not np.all(np.isfinite(np.asarray(a, np.float64))):
            raise ValueError("points, normals and st must be finite")
    if m.orientation != "rightHanded":
        raise ValueError("patina writes rightHanded meshes only")
    if m.subsets:
        seen = np.zeros(len(t), np.int64)
        for s in m.subsets:
            f = np.asarray(s.faces, np.int64)
            if len(f) == 0 or f.min() < 0 or f.max() >= len(t):
                raise ValueError(f"subset {s.name}: face indices empty or out of range")
            np.add.at(seen, f, 1)
        if not np.all(seen == 1):
            raise ValueError("subsets must hold every face exactly once (the runtime drops the rest)")


def mesh_prim(m: MeshData, indent: str = "    ") -> str:
    """The ``def Mesh`` block, every line prefixed with ``indent``."""
    check_mesh(m)
    i2 = indent + "    "
    api = ' (\n' + f'{indent}    prepend apiSchemas = ["MaterialBindingAPI"]\n{indent})' if m.material else ""
    out = [f'{indent}def Mesh "{prim_name(m.name)}"{api}\n', f"{indent}{{\n"]
    out.append(f"{i2}uniform bool doubleSided = {1 if m.double_sided else 0}\n")
    out.append(f"{i2}float3[] extent = {_tuples(m.extent(), 9, 2, i2)}\n")
    out.append(f"{i2}int[] faceVertexCounts = {_ints(np.full(len(m.triangles), 3), 32, i2)}\n")
    out.append(f"{i2}int[] faceVertexIndices = {_ints(m.triangles, 24, i2)}\n")
    if m.material:
        out.append(f"{i2}rel material:binding = <{m.material}>\n")
    out.append(f"{i2}normal3f[] normals = {_tuples(m.normals, 7, 4, i2)} (\n")
    out.append(f'{i2}    interpolation = "vertex"\n{i2})\n')
    out.append(f'{i2}uniform token orientation = "{m.orientation}"\n')
    out.append(f"{i2}point3f[] points = {_tuples(m.points, 9, 4, i2)}\n")
    out.append(f"{i2}texCoord2f[] primvars:st = {_tuples(m.st, 9, 4, i2)} (\n")
    out.append(f'{i2}    interpolation = "vertex"\n{i2})\n')
    out.append(f'{i2}uniform token subdivisionScheme = "none"\n')
    if m.subsets:
        out.append(f'{i2}uniform token subsetFamily:materialBind:familyType = "partition"\n')
    for s in m.subsets:
        api = (' (\n' + f'{i2}    prepend apiSchemas = ["MaterialBindingAPI"]\n{i2})') if s.material else ""
        out.append(f'\n{i2}def GeomSubset "{prim_name(s.name)}"{api}\n{i2}{{\n')
        out.append(f'{i2}    uniform token elementType = "face"\n')
        out.append(f'{i2}    uniform token familyName = "materialBind"\n')
        out.append(f"{i2}    int[] indices = {_ints(np.sort(np.asarray(s.faces)), 24, i2 + '    ')}\n")
        if s.material:
            out.append(f"{i2}    rel material:binding = <{s.material}>\n")
        out.append(f"{i2}}}\n")
    out.append(f"{indent}}}\n")
    return "".join(out)


def asset_usda(root: str, meshes: list[MeshData], *, stage_metadata: str, material_file: str | None,
               comment: str = "") -> str:
    """``asset.usda``: ``/<root>`` (default prim) with a ``Looks`` scope that references the material file's
    ``/Looks`` and the meshes. Bindings point inside ``/<root>``, so they survive the reference from
    ``mod.usda`` (internals 9: a binding to a prim outside the referenced asset does not)."""
    root = prim_name(root)
    doc = f'    doc = "{_esc(comment)}"\n' if comment else ""
    out = [f'#usda 1.0\n(\n    defaultPrim = "{root}"\n', stage_metadata, doc, ")\n\n",
           f'def Xform "{root}" (\n    kind = "component"\n)\n{{\n']
    if material_file:
        out.append(f'    def Scope "Looks" (\n        prepend references = @./{material_file}@</Looks>\n    )\n'
                   "    {\n    }\n\n")
    out.append("\n".join(mesh_prim(m, "    ") for m in meshes))
    out.append("}\n")
    return "".join(out)


def mod_usda(hash16: str, asset_file: str, asset_root: str, *, stage_metadata: str, comment: str = "") -> str:
    """``mod.usda``: replaces the captured mesh ``mesh_<HASH>`` with the asset (internals 9 layout, as kimscene):
    ``/RootNode/meshes/mesh_<HASH>`` with ``preserveOriginalDrawCall = 0`` and a ``replacement`` child that
    references ``./<asset_file></<asset_root>>``. No transform in between: the asset's points are already in the
    game mesh's object space (profile units)."""
    h = mesh_hash(hash16)
    doc = f'    doc = "{_esc(comment)}"\n' if comment else ""
    return ('#usda 1.0\n(\n    defaultPrim = "RootNode"\n' + stage_metadata + doc + ")\n\n"
            'def Xform "RootNode"\n{\n'
            '    def Scope "meshes"\n    {\n'
            f'        def Xform "mesh_{h}"\n        {{\n'
            "            int preserveOriginalDrawCall = 0\n\n"
            f'            def Xform "replacement" (\n'
            f"                prepend references = @./{asset_file}@</{prim_name(asset_root)}>\n"
            "            )\n            {\n            }\n"
            "        }\n    }\n}\n")


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


__all__ = ["MeshData", "Subset", "mesh_prim", "asset_usda", "mod_usda", "mesh_hash", "prim_name", "check_mesh"]
