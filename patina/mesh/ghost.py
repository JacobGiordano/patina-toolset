"""Capture ghost and ``align_to`` (docs/mesh-bake.md).

A *capture ghost* is the original game mesh an asset replaces, read from a USD file (a Remix capture's mesh
file). Previews draw it over the asset with its bounding box and pivot, and the readout reports how the two
differ. ``align_to(ghost, anchor=..., axes=...)`` moves the whole asset so that an anchor point of its bounding
box lands on the same anchor point of the ghost's box: the game places a replacement at the original's pivot,
so an asset modelled around its own centre appears shifted when the original's pivot is off-centre.

    g = ghost.load_ghost("captures/mesh_683E86E4F49FBCCE.usda", profile="remix:fallout4")
    off = ghost.align_offset(mesh_lo, mesh_hi, g.lo, g.hi, "bottom_center", "xyz")
    rep = ghost.compare(mesh_lo + off, mesh_hi + off, g, applied=off)

The file is read in the Blender worker with the pxr that ships with Blender (op ``read_usd_mesh``), so the
main venv needs no usd-core. Reads are cached on disk by the file's sha256 (internals 7).

Units: the ghost's points are converted to patina's frame (metres, right-handed, +Z up) by the profile:

| profile | conversion |
|---|---|
| ``remix:fallout4`` | divide by 70 (units per metre, internals 9); Z-up as is |
| ``metres`` | none |
| ``stage`` | the file's own ``metersPerUnit`` and ``upAxis`` (Y-up is turned to Z-up: (x, y, z) -> (x, -z, y)) |
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import patina
from patina.core.diagnostics import Diagnostic
from patina.lang.ir import canonical, sha256_hex
from patina.mesh.client import Worker, WorkerError, cache_root, new_job_id

PROFILES = {"remix:fallout4": {"units_per_metre": 70.0, "up_axis": "Z"},
            "metres": {"units_per_metre": 1.0, "up_axis": "Z"},
            "stage": None}
ANCHORS = ("center", "bottom_center", "top_center", "min_corner")
SIZE_WARN = 0.10            # W413: more than 10% off on an axis
OFFSET_WARN = 0.005         # W415: bounding boxes more than 5 mm apart without align_to
CACHE_VERSION = 1


class GhostError(ValueError):
    def __init__(self, diagnostic: Diagnostic):
        self.diagnostic = diagnostic
        super().__init__(f"{diagnostic.code} {diagnostic.message}")


@dataclass
class Ghost:
    path: str
    prim: str
    profile: str
    points: np.ndarray               # (N, 3) float32, metres, patina frame (Z up)
    triangles: np.ndarray            # (T, 3) uint32
    info: dict
    warnings: list[Diagnostic] = field(default_factory=list)

    @property
    def lo(self) -> np.ndarray:
        return self.points.astype(np.float64).min(axis=0)

    @property
    def hi(self) -> np.ndarray:
        return self.points.astype(np.float64).max(axis=0)


def anchor_point(lo, hi, anchor: str) -> np.ndarray:
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    c = (lo + hi) / 2
    if anchor == "center":
        return c
    if anchor == "bottom_center":
        return np.array([c[0], c[1], lo[2]])
    if anchor == "top_center":
        return np.array([c[0], c[1], hi[2]])
    if anchor == "min_corner":
        return lo.copy()
    raise ValueError(f"unknown anchor {anchor!r}; anchors: {', '.join(ANCHORS)}")


def align_offset(mesh_lo, mesh_hi, ghost_lo, ghost_hi, anchor: str = "bottom_center", axes: str = "xyz") -> np.ndarray:
    """The translation that puts the mesh box's ``anchor`` point on the ghost box's, on the given axes only."""
    d = anchor_point(ghost_lo, ghost_hi, anchor) - anchor_point(mesh_lo, mesh_hi, anchor)
    mask = np.array([c in axes for c in "xyz"], bool)
    return np.where(mask, d, 0.0) + 0.0


def compare(mesh_lo, mesh_hi, g: Ghost, applied=None, aligned: dict | None = None) -> dict:
    """The ghost readout: sizes, size difference, and where the boxes sit relative to the shared pivot
    (the origin). ``mesh_lo``/``mesh_hi`` are the mesh's box as previewed (after any alignment); ``applied``
    is the offset align_to applied (None without align_to)."""
    mlo, mhi = np.asarray(mesh_lo, np.float64), np.asarray(mesh_hi, np.float64)
    glo, ghi = g.lo, g.hi
    ms, gs = mhi - mlo, ghi - glo
    r = lambda v: [round(float(x), 6) for x in v]  # noqa: E731
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = np.where(gs > 1e-9, (ms - gs) / gs * 100.0, 0.0)
    out = {
        "file": g.path, "prim": g.prim, "profile": g.profile,
        "ghost_bounds": {"min": r(glo), "max": r(ghi), "size": r(gs)},
        "mesh_bounds": {"min": r(mlo), "max": r(mhi), "size": r(ms)},
        "size_difference": r(ms - gs),                      # mesh minus ghost, metres
        "size_difference_pct": [round(float(x), 2) for x in pct],
        "min_difference": r(mlo - glo),
        "max_difference": r(mhi - ghi),
        "centre_difference": r((mlo + mhi) / 2 - (glo + ghi) / 2),
        # pivot: both meshes share the origin (the game's pivot); where does each box's bottom centre sit?
        "ghost_bottom_centre_from_pivot": r(anchor_point(glo, ghi, "bottom_center")),
        "mesh_bottom_centre_from_pivot": r(anchor_point(mlo, mhi, "bottom_center")),
        "align_to": None,
        "max_abs_box_difference": round(float(max(np.abs(mlo - glo).max(), np.abs(mhi - ghi).max())), 6),
    }
    if applied is not None:
        out["align_to"] = dict(aligned or {}, offset=r(applied))
    return out


def ghost_warnings(rep: dict, file: str | None = None) -> list[Diagnostic]:
    out = []
    pct = rep["size_difference_pct"]
    worst = int(np.argmax(np.abs(pct)))
    if abs(pct[worst]) > SIZE_WARN * 100:
        out.append(Diagnostic("W413", f"the mesh is {pct[worst]:+.1f}% {'xyz'[worst]} against its capture ghost "
                              f"(mesh {rep['mesh_bounds']['size'][worst]:.4f} m, ghost "
                              f"{rep['ghost_bounds']['size'][worst]:.4f} m)",
                              "check the dimensions and the capture's profile (units)", file,
                              data={"size_difference_pct": pct}))
    if rep["align_to"] is None:
        c = [m - g for m, g in zip(rep["mesh_bottom_centre_from_pivot"], rep["ghost_bottom_centre_from_pivot"])]
        if max(abs(x) for x in c) > OFFSET_WARN:
            off = [round(-x, 6) + 0.0 for x in c]
            out.append(Diagnostic("W415", "the mesh's bottom centre is "
                                  f"({', '.join(f'{x:+.4f}' for x in c)}) m from the capture ghost's; the game "
                                  "would show it shifted",
                                  "add align_to(ghost) (anchor \"bottom_center\" by default)", file,
                                  data={"bottom_centre_difference": [round(x, 6) for x in c],
                                        "suggested_offset": off}))
    return out


# --------------------------------------------------------------------------- reading


def _convert(points: np.ndarray, info: dict, profile: str) -> np.ndarray:
    p = points.astype(np.float64)
    if profile == "stage":
        p = p * float(info["meters_per_unit"])
        if info["up_axis"] == "Y":
            p = np.stack([p[:, 0], -p[:, 2], p[:, 1]], axis=1)
        return p
    rec = PROFILES[profile]
    return p / rec["units_per_metre"]


def _key(sha: str, prim: str | None, blender: str, space: str = "local") -> tuple[str, dict]:
    rec = {"cache": CACHE_VERSION, "kind": "ghost", "subgraph": sha, "settings": {"prim": prim, "space": space},
           "tool": {"blender": blender, "patina": patina.__version__}, "device": ""}
    return sha256_hex(canonical(rec)), rec


def _cache_dir(key: str) -> Path:
    return cache_root() / f"v{CACHE_VERSION}" / "ghost" / key[:2] / key


def _cache_get(key, rec):
    d = _cache_dir(key)
    try:
        meta = json.loads((d / "meta.json").read_text())
        if meta.get("record") != json.loads(json.dumps(rec)):
            return None
        return (np.load(d / "points.npy", allow_pickle=False), np.load(d / "triangles.npy", allow_pickle=False),
                meta["info"])
    except (OSError, ValueError, KeyError):
        return None


def _cache_put(key, rec, pts, tris, info) -> None:
    d = _cache_dir(key)
    if d.exists():
        return
    tmp = d.with_name(d.name + f".tmp-{os.getpid()}")
    try:
        tmp.mkdir(parents=True, exist_ok=True)
        np.save(tmp / "points.npy", pts, allow_pickle=False)
        np.save(tmp / "triangles.npy", tris, allow_pickle=False)
        (tmp / "meta.json").write_text(json.dumps({"record": rec, "info": info, "created": time.time()}))
        os.replace(tmp, d)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)


def load_ghost(path: str | Path, prim: str | None = None, profile: str = "remix:fallout4", *,
               worker: Worker | None = None, use_cache: bool = True, display: str | None = None, space: str = "local") -> Ghost:
    """Read the ghost mesh. space: "local" its own points, "world" moved to where it stands in the file. Raises ``GhostError`` (E414) for a missing or unreadable file or prim, and
    ``WorkerError`` when the worker itself fails."""
    from patina.mesh.build import blender_version_string

    path = Path(path)
    shown = display or str(path)
    if profile not in PROFILES:
        raise GhostError(Diagnostic("E414", f"unknown capture profile {profile!r}",
                                    "profiles: " + ", ".join(PROFILES)))
    if path.suffix.lower() not in (".usd", ".usda", ".usdc"):
        raise GhostError(Diagnostic("E414", f"{shown} is not a USD file (.usd, .usda, .usdc)"))
    try:
        data = path.read_bytes()
    except OSError as e:
        raise GhostError(Diagnostic("E414", f"cannot read {shown}: {e.strerror or e}")) from None
    sha = hashlib.sha256(data).hexdigest()
    hit = None
    key = rec = None
    if use_cache:
        try:
            key, rec = _key(sha, prim, blender_version_string(worker.blender if worker else None), space)
            hit = _cache_get(key, rec)
        except OSError:
            key = None
    if hit is None:
        own = worker is None
        w = worker or Worker()
        job = new_job_id("ghost")
        try:
            if not w.alive():
                w.start()
            jd = w.jobs_root / job
            jd.mkdir(parents=True, exist_ok=False)
            name = "ghost" + path.suffix.lower()
            (jd / name).write_bytes(data)
            try:
                args = {"file": name, "space": space}
                if prim is not None:
                    args["prim"] = prim
                resp = w.call("read_usd_mesh", args, job=job)
                arrays = w.load_arrays(resp)
            except WorkerError as e:
                if e.code in ("E_GEOMETRY", "E_ARG"):
                    raise GhostError(Diagnostic("E414", f"{shown}: {e.message}")) from None
                raise
            finally:
                shutil.rmtree(jd, ignore_errors=True)
        finally:
            if own:
                w.close()
        pts, tris, info = arrays["points"], arrays["triangles"], resp["result"]
        if key:
            _cache_put(key, rec, pts, tris, info)
    else:
        pts, tris, info = hit
    g = Ghost(path=shown, prim=info["prim"], profile=profile,
              points=_convert(pts, info, profile).astype(np.float32), triangles=tris.astype(np.uint32), info=info)
    if prim is None and info.get("mesh_prim_count", 1) > 1:
        g.warnings.append(Diagnostic("W414", f"{shown} has {info['mesh_prim_count']} mesh prims; using "
                                     f"{info['prim']}", "pick one with capture(..., prim=\"/path\"): " +
                                     ", ".join(info["mesh_prims"][:8]),
                                     data={"mesh_prims": info["mesh_prims"][:50]}))
    return g


__all__ = ["Ghost", "GhostError", "load_ghost", "align_offset", "anchor_point", "compare", "ghost_warnings",
           "PROFILES", "ANCHORS"]
