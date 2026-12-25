"""An asset recipe from recipe to baked maps (docs/mesh-bake.md).

    from patina.mesh import pipeline
    st = pipeline.prepare_file("tests/recipes_assets/ammo_crate.asset", size=1024, bakes=("ao", "edge_convex"))
    st.mesh                 # the packed (and aligned) frozen mesh
    st.maps["position"]     # UV-space raster maps at `size`
    st.ao.ao, st.edges.convex, st.ghost_report

Order: Blender build (disk cache) -> frozen mesh -> xatlas pack at the recipe's atlas(...) -> capture ghost and
align_to (a translation of the packed mesh; UVs do not change) -> UV-space raster -> Cycles AO (disk cache) ->
edge-distance pass. One Blender worker serves the build, the ghost and the AO bake.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from patina.core.diagnostics import Diagnostic

BAKE_MAPS = ("ao", "edge_convex", "edge_concave")
DEFAULT_ATLAS = {"resolution": 2048, "texel_density": None, "padding": 8}


class PipelineError(Exception):
    """The recipe or a stage failed; ``diagnostics`` holds what to show (errors and earlier warnings)."""

    def __init__(self, diagnostics: list[Diagnostic], internal: bool = False):
        self.diagnostics = diagnostics
        self.internal = internal
        super().__init__("; ".join(f"{d.code} {d.message}" for d in diagnostics))


@dataclass
class AssetState:
    file: str
    ir: dict
    build: object                          # patina.mesh.build.MeshBuild
    layout: object                         # patina.mesh.uv.UVLayout (of the unaligned mesh)
    mesh: object                           # FrozenMesh: packed, and moved by align_to
    size: int
    maps: object = None                    # RasterMaps at `size`
    ao: object = None                      # AOResult
    edges: object = None                   # EdgeMaps
    ghost: object = None                   # Ghost
    ghost_report: dict | None = None
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    warnings: list[Diagnostic] = field(default_factory=list)
    timings: dict = field(default_factory=dict)

    def field(self, name: str) -> np.ndarray:
        if name == "ao":
            return self.ao.ao
        if name in ("edge_convex", "edge_concave"):
            return self.edges[name]
        return self.maps[name]

    def report(self) -> dict:
        lay = self.layout.report()
        out = {"file": self.file, "size": self.size, "triangles": self.mesh.n_triangles,
               "vertices": self.mesh.n_vertices, "parts": self.mesh.parts, "materials": self.mesh.materials,
               "sharp_edges": self.mesh.n_sharp,
               "atlas": {k: lay[k] for k in ("resolution", "padding", "texel_density", "utilization") if k in lay},
               "islands": len(self.layout.islands),
               "align_offset": [round(float(x), 6) for x in self.offset],
               "timings_ms": {k: round(v, 1) for k, v in self.timings.items()}}
        if self.maps is not None:
            out["covered_texels"] = self.maps.covered_texels
            out["overlap_texels"] = self.maps.overlap_texels
        if self.ao is not None:
            out["ao"] = self.ao.report()
        if self.edges is not None:
            e = self.edges
            out["edges"] = {"max_distance_m": e.settings.max_distance, "max_angle_deg": e.settings.max_angle,
                            "min_axis_angle_deg": e.settings.min_axis_angle, "segments": e.segments,
                            "ms": round(e.ms, 1)}
        if self.ghost_report is not None:
            out["ghost"] = self.ghost_report
        return out


def translate(mesh, offset) -> object:
    """The frozen mesh moved by ``offset`` (metres): positions and sharp-edge endpoints."""
    off = np.asarray(offset, np.float64)
    if not np.any(off):
        return mesh
    pos = (mesh.position.astype(np.float64) + off).astype(np.float32)
    seg = (mesh.sharp_segments.astype(np.float64).reshape(-1, 2, 3) + off).reshape(-1, 6).astype(np.float32)
    return dataclasses.replace(mesh, position=pos, sharp_segments=seg)


def _ghost_path(ir: dict, rec: dict, file: str) -> Path:
    p = Path(rec["path"])
    if p.is_absolute():
        return p
    src = (ir.get("source") or {}).get("path") or file
    return Path(src).parent / p


# In-process memo of UV packs, keyed by the mesh cache key and the atlas settings. None (the CLI) packs every
# time; the MCP server sets a dict, so build -> sheet -> render -> export of one asset packs once.
PACK_MEMO: dict | None = None
PACK_MEMO_SIZE = 8


def _pack(UV, fm, key: str | None, atlas: dict):
    args = (int(atlas["resolution"]), atlas.get("texel_density"), int(atlas["padding"]))
    memo = PACK_MEMO
    if memo is None or not key:
        return UV.pack(fm, *args)
    k = (key, args)
    hit = memo.get(k)
    if hit is not None:
        return hit
    layout = UV.pack(fm, *args)
    while len(memo) >= PACK_MEMO_SIZE:
        memo.pop(next(iter(memo)))
    memo[k] = layout
    return layout


def need_mesh(r) -> None:
    """Stops with a clear word at a recipe with model(...), which has no atlas."""
    if r.model is not None:
        raise PipelineError([Diagnostic("E417", "this recipe is a model(...): it brings its own textures, so it has no atlas to bake, render or measure",
                                        "patina look and patina sheet draw it, patina mesh counts it, patina export writes it", r.file)])


def prepare(r, *, size: int | None = None, bakes=(), worker=None, use_cache: bool = True,
            raster: bool = True, ghost: bool = True, allow_blender_version: bool = False,
            uv_fallback: bool = False) -> AssetState:
    """Run an ``AssetResult`` (patina.lang.asset / patina.mesh.cli_mesh.compile_any) through the pipeline.
    ``bakes`` names the maps to bake (any of ``ao``, ``edge_convex``, ``edge_concave``) whether or not the recipe
    lists them. ``uv_fallback`` (previews): when the atlas does not fit at the recipe's texel density (E432), pack
    at the largest density that fits and keep the E432 among the warnings instead of failing. Raises
    ``PipelineError``."""
    from patina.mesh import frozen as F
    from patina.mesh import raster as R
    from patina.mesh import uv as UV
    from patina.mesh.build import build_record
    from patina.mesh.client import Worker, WorkerError
    from patina.mesh.cli_mesh import mesh_warnings, worker_diagnostic

    file = r.file
    bad = [d for d in r.diagnostics if d.is_error and d.code not in ("E212", "E302") and not r.texture_side(d)]
    if r.ir is None or not r.mesh_ok or bad:
        raise PipelineError(bad or r.diagnostics)
    for b in bakes:
        if b not in BAKE_MAPS:
            raise PipelineError([Diagnostic("E410", f"unknown bake '{b}'", "bakes: " + ", ".join(BAKE_MAPS), file)])
    need_mesh(r)
    mrec = r.ir["mesh"]
    t = {}
    warnings: list[Diagnostic] = [d for d in r.diagnostics if not d.is_error]
    own = worker is None
    w = worker or Worker(allow_blender_version=allow_blender_version)
    try:
        t0 = time.perf_counter()
        try:
            b = build_record(r.build_record(), worker=w, use_cache=use_cache)
        except WorkerError as e:
            d = worker_diagnostic(e, r, file)
            raise PipelineError([d], internal=d.code in ("E504", "E506", "E413")) from None
        t["build"] = (time.perf_counter() - t0) * 1000
        warnings += mesh_warnings(b.summary(), file, b) + [Diagnostic(c, m, None, file) for c, m in b.warnings]
        try:
            fm = F.from_arrays(b.arrays, b.header)
        except F.FrozenMeshError as e:
            raise PipelineError(e.diagnostics, internal=True) from None
        atlas = dict(DEFAULT_ATLAS, **(mrec.get("uv") or {}))
        t0 = time.perf_counter()
        try:
            layout = _pack(UV, fm, b.key, atlas)
        except UV.UVPackError as e:
            diags = [dataclasses.replace(d, file=d.file or file) for d in e.diagnostics]
            if not (uv_fallback and all(d.code == "E432" for d in diags) and atlas.get("texel_density")):
                raise PipelineError(diags) from None
            warnings += [dataclasses.replace(d, message=d.message + "; this preview packed at the largest density "
                                                                    "that fits") for d in diags]
            try:
                layout = UV.pack(fm, int(atlas["resolution"]), None, int(atlas["padding"]))
            except UV.UVPackError as e2:
                raise PipelineError(e2.diagnostics) from None
        t["pack"] = (time.perf_counter() - t0) * 1000
        warnings += list(layout.warnings) if hasattr(layout, "warnings") else []
        mesh = layout.mesh
        st = AssetState(file=file, ir=r.ir, build=b, layout=layout, mesh=mesh,
                        size=int(size or layout.resolution), warnings=warnings, timings=t)
        if ghost and mrec.get("ghost"):
            from patina.mesh import ghost as G

            g = mrec["ghost"]
            t0 = time.perf_counter()
            try:
                st.ghost = G.load_ghost(_ghost_path(r.ir, g, file), g.get("prim"), g.get("profile", "remix:fallout4"),
                                        worker=w, use_cache=use_cache, display=g["path"])
            except G.GhostError as e:
                raise PipelineError([dataclasses.replace(e.diagnostic, file=file)]) from None
            except WorkerError as e:
                d = worker_diagnostic(e, r, file)
                raise PipelineError([d], internal=True) from None
            t["ghost"] = (time.perf_counter() - t0) * 1000
            warnings += [dataclasses.replace(d, file=file) for d in st.ghost.warnings]
            lo = mesh.position.astype(np.float64).min(axis=0)
            hi = mesh.position.astype(np.float64).max(axis=0)
            al = mrec.get("align")
            if al:
                st.offset = G.align_offset(lo, hi, st.ghost.lo, st.ghost.hi, al["anchor"], al["axes"])
                st.mesh = translate(mesh, st.offset)
                lo, hi = lo + st.offset, hi + st.offset
            st.ghost_report = G.compare(lo, hi, st.ghost, applied=st.offset if al else None, aligned=al)
            warnings += G.ghost_warnings(st.ghost_report, file)
        if raster or bakes:
            t0 = time.perf_counter()
            st.maps = R.rasterize(st.mesh, st.size)
            t["raster"] = (time.perf_counter() - t0) * 1000
            warnings += list(st.maps.warnings)
        settings = mrec.get("bake_settings") or {}
        if "ao" in bakes:
            from patina.mesh import bake as BK

            s = BK.AOSettings(samples=int(settings.get("ao_samples", 128)),
                              distance=float(settings.get("ao_distance", 0.2)))
            t0 = time.perf_counter()
            try:
                st.ao = BK.bake_ao(st.mesh, st.size, s, maps=st.maps, worker=w, use_cache=use_cache)
            except WorkerError as e:
                d = worker_diagnostic(e, r, file)
                raise PipelineError([Diagnostic("E416", "AO bake failed: " + d.message, d.hint, file)],
                                    internal=True) from None
            t["ao"] = (time.perf_counter() - t0) * 1000
            warnings += st.ao.warnings
        if "edge_convex" in bakes or "edge_concave" in bakes:
            from patina.mesh import edges as ED

            t0 = time.perf_counter()
            st.edges = ED.edge_distance(st.mesh, st.maps, ED.EdgeSettings(
                max_distance=float(settings.get("edge_max", 0.05))))
            t["edges"] = (time.perf_counter() - t0) * 1000
        return st
    finally:
        if own:
            w.close()


def prepare_file(path: str, **kw) -> AssetState:
    from patina.mesh.cli_mesh import compile_any

    return prepare(compile_any(path), **kw)


__all__ = ["AssetState", "PipelineError", "prepare", "prepare_file", "translate", "BAKE_MAPS"]
