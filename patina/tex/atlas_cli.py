"""Command line for atlas materials: `patina render FILE.asset` and the material modes
of `patina sheet FILE.asset` (patina.mesh.cli_mesh).

    patina render crate.asset [--size N] [-o DIR] [--json] [--no-cache]
        every channel of the asset's atlas material as PNG (albedo sRGB, normal as the tangent-space
        DirectX map n * 0.5 + 0.5, roughness, metallic, height normalised, ao), plus a seam check
    patina sheet crate.asset --mode material | material_normals
        the 3D contact sheet with the material on the mesh, normal map decoded in the runtime's frame

The render size defaults to the atlas resolution (`atlas(resolution=...)`).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from patina.core.diagnostics import Diagnostic, format_text, to_json

EXIT_OK, EXIT_RECIPE, EXIT_INTERNAL = 0, 1, 2
CHANNELS = ("albedo", "normal", "roughness", "metallic", "height", "ao")


def asset_material_state(file: str, size: int | None, use_cache: bool = True, worker=None):
    """(AssetState, EvalResult, warnings) of an asset's atlas material. Raises PipelineError
    (recipe or build errors, or an asset without material(...))."""
    from patina.core.evaluator import EvaluationError
    from patina.mesh import pipeline as PL
    from patina.mesh.cli_mesh import compile_any
    from patina.tex.atlas import evaluate_asset

    r = compile_any(file)
    blocking = [d for d in r.diagnostics if d.is_error and d.code != "E212"]   # E212: export()
    if r.ir is None or blocking:
        raise PL.PipelineError(blocking or r.diagnostics)
    PL.need_mesh(r)
    if not any(n.get("type") == "material" for n in r.ir.get("nodes", [])):
        raise PL.PipelineError([Diagnostic("E209", "the asset has no material(...)",
                                           "add material(base=..., layers=[...]) after mesh(...)", file)])
    bakes = tuple(r.ir["mesh"].get("bake") or ())
    fell_back = []
    while True:
        st = PL.prepare(r, size=size, bakes=bakes, use_cache=use_cache, worker=worker)
        t0 = time.perf_counter()
        try:
            res = evaluate_asset(st)
            break
        except EvaluationError as e:
            # the default size (the atlas resolution) did not fit the texture budget: halve it and say so
            # (an explicit size fails with E505 as asked)
            if (size is None or fell_back) and st.size > 1024 and \
                    any(d.get("code") == "E505" for d in e.diagnostics):
                fell_back.append(st.size)
                size = st.size // 2
                continue
            raise PL.PipelineError([_diag(d, file) for d in e.diagnostics]) from None
    st.timings["material"] = (time.perf_counter() - t0) * 1000
    warns = [d for d in r.diagnostics if not d.is_error] + [_diag(w, file) for w in res.warnings]
    if fell_back:
        res.stats = dict(res.stats or {}, fell_back_from=fell_back[0])
        warns.append(Diagnostic(
            "W418", f"the material was rendered at {st.size} px, not at the atlas resolution {fell_back[0]}: "
                    f"{fell_back[0]} needs more than the texture budget", "pass size= to choose (an explicit size "
                    "that does not fit stops with E505); the memory line of the readout says what fits",
            file, data={"size": st.size, "atlas": fell_back[0]}))
    return st, res, warns


def memory_line(st, res) -> str | None:
    """Texture memory of the material at this size and the largest size that fits. What must fit is the largest
    single step (``patina.core.memory``); the plan is made before the render, so the same recipe and size give
    the same numbers whatever ran before in the process."""
    from patina.core.evaluator import pool_budget
    from patina.tex.atlas import fits_up_to

    mem = (res.stats or {}).get("memory")
    if not mem:
        return None
    peak, budget = mem["peak"], mem["budget"]
    fit = fits_up_to(int(mem["largest_step"]), int(st.size), pool_budget)
    res_ = int(st.layout.resolution)
    tail = "" if fit >= res_ else f"; the atlas resolution {res_} does not fit (W418 / E505 there)"
    return (f"memory: texture peak {peak / 2**20:.0f} MiB of a {budget / 2**20:.0f} MiB budget at {st.size} px; "
            f"fits up to about {fit} px{tail}")


def _diag(d: dict, file: str) -> Diagnostic:
    return Diagnostic(d["code"], d["message"], d.get("hint"), file, data=d.get("data"))


def channel_images(res) -> dict:
    """Channel name -> PIL image (8 bit)."""
    from patina.cli import to_image

    f = res.fields
    out = {}
    for ch in CHANNELS:
        if ch not in f:
            continue
        out[ch] = to_image(f[ch], "Vec3" if ch == "normal" else ("Color" if ch == "albedo" else None))
    return out


def seam_summary(st, res) -> dict:
    from patina.tex.seams import seam_report

    rep = seam_report(st.mesh, res.fields, st.size)
    out = {"seams": rep["seams"], "checked": rep["checked"],
           "ratio": {k: round(v["ratio"], 2) for k, v in rep["channels"].items()},
           # channels flat inside the islands: the step at the cuts (p90), not a ratio to ~0
           "flat_step": {k: round(v["p90"], 4) for k, v in rep["channels"].items() if v.get("flat")}}
    # the same on cuts across smooth surfaces only (no crease sharper than the mesh's edge_angle), where
    # any step is a real seam and not a colour change that follows the geometry
    angle = float(((st.ir or {}).get("mesh") or {}).get("edge_angle", 20.0))
    sm = seam_report(st.mesh, res.fields, st.size, max_angle=angle)
    out["smooth_checked"] = sm["checked"]
    out["smooth_ratio"] = {k: round(v["ratio"], 2) for k, v in sm["channels"].items()}
    out["smooth_flat_step"] = {k: round(v["p90"], 4) for k, v in sm["channels"].items() if v.get("flat")}
    return out


def seam_ratio_text(seams: dict, smooth: bool = False) -> str:
    """'albedo 1.6, roughness 3.1, ...'; a channel flat inside the islands reads 'metallic flat, step 1 at
    cuts' (its ratio to a near-zero change within a texel means nothing)."""
    flat = seams.get("smooth_flat_step" if smooth else "flat_step") or {}
    parts = []
    for k, v in seams["smooth_ratio" if smooth else "ratio"].items():
        if k in flat:
            parts.append(f"{k} flat" + (f", step {flat[k]:.3g} at cuts" if flat[k] > 0 else ""))
        else:
            parts.append(f"{k} {v:g}")
    return ", ".join(parts)


def material_lines(st, res, seams: dict | None) -> list[str]:
    m = res.material
    lo, hi = m["height_range"]
    lines = [f"atlas {st.size} x {st.size}, {st.layout.density_at(st.size):.0f} texels "
             f"per metre, {int(st.maps['island_id'].max())} islands",
             f"height {lo * 1000:.3f} .. {hi * 1000:.3f} mm (depth {1000 * (hi - lo):.3f} mm); normal: tangent "
             f"space, DirectX (+Y down), runtime frame per triangle; gutter filled"]
    mem = memory_line(st, res)
    if mem:
        lines.append(mem)
    for L in m.get("layers", []):
        half = f"over half {L['over_half']:6.2f}%  " if L.get("over_half") is not None else ""
        lines.append(f"  layer {L['name']:<12} {L['mode']:<12} covers {L['coverage']:6.2f}% of the mesh  {half}"
                     f"visible {L['visible']:6.2f}%  writes {', '.join(L['channels']) or 'nothing'}")
    if seams:
        lines.append(f"seams: {seams['checked']} UV cuts checked; difference across a cut / within one texel: "
                     + seam_ratio_text(seams)
                     + " (about 1 is seamless; colour steps on creases follow the geometry, e.g. AO dirt)")
        if seams.get("smooth_ratio"):
            lines.append(f"seams on smooth surfaces only ({seams['smooth_checked']} cuts, no crease): "
                         + seam_ratio_text(seams, smooth=True))
        elif "smooth_checked" in seams:
            lines.append("seams on smooth surfaces only: none (every UV cut lies on a crease)")
    return lines


STATS_CHANNELS = ("albedo", "roughness", "metallic", "height")


def _restriction(doc: dict, parts, materials, file: str) -> tuple[list, list]:
    """Check parts= / materials= names against the asset; E401 / E403 with suggestions."""
    from patina.lang.sig import suggest
    from patina.mesh import pipeline as PL

    from patina.lang.asset import ir_materials

    m = doc["mesh"]
    known_parts = [p["name"] for p in m["parts"]]
    known_mats = ir_materials(m["parts"])
    bad = []
    for want, known, code, what in ((parts, known_parts, "E401", "part"), (materials, known_mats, "E403", "material")):
        for n in want:
            if n not in known:
                sug = suggest(n, known)
                bad.append(Diagnostic(code, f"stats: no {what} named '{n}'",
                                      (f"did you mean '{sug[0]}'? " if sug else "") + f"{what}s: " + ", ".join(known),
                                      file, data={"name": n, "valid": known}))
    if bad:
        raise PL.PipelineError(bad)
    return known_parts, known_mats


def _as_list(x) -> list:
    if not x:
        return []
    if isinstance(x, str):
        return [s.strip() for s in x.split(",") if s.strip()]
    return [str(s) for s in x]


def asset_stats_values(file: str, names=None, size: int | None = 512, above=None, use_cache: bool = True,
                       worker=None, parts=None, materials=None) -> tuple[dict, list]:
    """`patina stats FILE.asset` (and the MCP stats tool on an asset): numbers only, no image. The material
    channels (or the named values: recipe names, name.output, layer:NAME.mask / .alpha / .<channel>) over
    the texels inside UV islands, each layer's coverage and visible share, the height range in mm, the seam
    ratios and the texture memory. ``parts`` / ``materials`` (names) restrict every number to the texels of
    those parts and material slots (both given: texels in both). Raises PipelineError."""
    from patina import cli
    from patina.core.evaluator import EvaluationError
    from patina.mesh import pipeline as PL
    from patina.mesh.cli_mesh import compile_any
    from patina.tex.atlas import evaluate_asset

    r = compile_any(file)
    blocking = [d for d in r.diagnostics if d.is_error and d.code != "E212"]
    if r.ir is None or blocking:
        raise PL.PipelineError(blocking or r.diagnostics)
    PL.need_mesh(r)
    doc = r.ir
    parts, materials = _as_list(parts), _as_list(materials)
    known_parts, _ = _restriction(doc, parts, materials, file)
    has_mat = any(n.get("type") == "material" for n in doc.get("nodes", []))
    names = list(dict.fromkeys(names or []))
    if not names:
        if not has_mat:
            raise PL.PipelineError([Diagnostic("E209", "the asset has no material(...): name the values to "
                                                       "measure", "patina stats FILE.asset NAME...", file)])
        names = [c for c in STATS_CHANNELS if c in doc.get("outputs", {})]
    try:
        refs = {n: cli._inspect_ref(doc, n) for n in names}
    except cli.RecipeErrors as e:
        raise PL.PipelineError([dataclasses_replace(d, file) for d in e.diagnostics]) from None
    layer_names = [n.get("params", {}).get("name", "") for n in doc.get("nodes", []) if n.get("type") == "layer"]
    alpha_refs = {}
    if has_mat:
        for ln in layer_names:
            try:
                alpha_refs[ln] = cli._inspect_ref(doc, f"layer:{ln}.alpha")
            except cli.RecipeErrors:
                pass
    # every material channel, as a sheet or an export evaluates them, so the memory line matches theirs
    req = list(dict.fromkeys(list(refs.values()) + list(doc.get("outputs", {})) + list(alpha_refs.values())))
    bakes = tuple(doc["mesh"].get("bake") or ())
    st = PL.prepare(r, size=size, bakes=bakes, use_cache=use_cache, worker=worker)
    t0 = time.perf_counter()
    try:
        res = evaluate_asset(st, outputs=req)
    except EvaluationError as e:
        raise PL.PipelineError([_diag(d, file) for d in e.diagnostics]) from None
    ms = (time.perf_counter() - t0) * 1e3
    cov = np.asarray(st.maps["coverage"]) > 0
    sel = cov.copy()
    if parts:
        pid = np.asarray(st.maps["part_id"])
        mesh_parts = list(st.mesh.parts)
        sel &= np.isin(pid, [mesh_parts.index(p) + 1 for p in parts if p in mesh_parts])
    if materials:
        mid = np.asarray(st.maps["material_id"])
        mesh_mats = list(st.mesh.materials)
        sel &= np.isin(mid, [mesh_mats.index(x) + 1 for x in materials if x in mesh_mats])
    restricted = bool(parts or materials)
    if restricted and not sel.any():
        raise PL.PipelineError([Diagnostic("E205", "stats: no texel lies on " + " and ".join(
            ([f"parts {', '.join(parts)}"] if parts else []) + ([f"materials {', '.join(materials)}"] if materials
                                                                else [])),
            "the part and the material slot do not overlap; check_asset lists which slots each part uses", file)])
    above = tuple(above) if above else cli.STATS_ABOVE
    m = res.material or {}
    items = []
    for n, ref in refs.items():
        arr = np.asarray(res.fields[ref])
        inside = arr[sel]
        inside = inside[None, :] if inside.ndim == 1 else inside[None, :, :]
        ftype = res.types.get(ref) or cli._field_type(doc, ref)
        unit = None
        if n == "height" and m.get("height_range"):        # the channel is normalised: back to millimetres
            lo, hi = (float(x) for x in m["height_range"])
            inside = (lo + inside.astype(np.float64) * (hi - lo)) * 1000.0
            unit = "mm"
        elif n.endswith(".height") or ".height" in ref:
            unit = "metres"
        rec = {"name": n, "ref": ref, **cli.field_numbers(inside, ftype, above if unit != "mm" else (0.0,))}
        from patina.tex.atlas_notes import item_notes

        nts = item_notes(doc, ref, float(st.layout.density_at(st.size)), int(st.size), int(st.layout.resolution),
                         (res.stats or {}).get("subtexel_notes") or {})
        if nts:
            rec["notes"] = nts
        if unit:
            rec["unit"] = unit
            for c in rec.get("components", {}).values():
                c["outside_0_1_pct"] = None          # millimetres / metres: 0..1 means nothing here
        items.append(rec)
    layers = []
    for L in m.get("layers", []):
        rec = {k: L[k] for k in ("name", "mode", "coverage", "over_half", "visible", "channels")
               if L.get(k) is not None}
        ref = alpha_refs.get(L["name"])
        if ref is not None and ref in res.fields:
            a = np.asarray(res.fields[ref], np.float64)
            whole = a[cov]
            rec["any_pct"] = round(100.0 * float(np.mean(whole > 1e-4)), 3)
            if L.get("over_half") is None:
                rec["over_half"] = round(100.0 * float(np.mean(whole > 0.5)), 3)
            if restricted:
                part = a[sel]
                rec["here"] = {"covers": round(100.0 * float(part.mean()), 3),
                               "any_pct": round(100.0 * float(np.mean(part > 1e-4)), 3),
                               "over_half": round(100.0 * float(np.mean(part > 0.5)), 3)}
        layers.append(rec)
    warns = [d for d in r.diagnostics if not d.is_error] + list(st.warnings) + [_diag(w, file) for w in res.warnings]
    seams = None
    if all(c in res.fields for c in ("albedo", "roughness")) and "normal" in res.fields:
        seams = seam_summary(st, res)
    out = {"ok": True, "file": file, "size": int(st.size), "texel_density_px_per_m": round(
        float(st.layout.density_at(st.size)), 1), "covered_texels": int(cov.sum()),
        "restricted_to": {"parts": parts, "materials": materials, "texels": int(sel.sum())} if restricted else None,
        "items": items,
        "layers": layers, "height_range_mm": [round(1000 * float(x), 4) for x in m.get("height_range", [0, 0])]
        if m else None, "seams": seams, "memory": memory_line(st, res), "evaluate_ms": round(ms, 1),
        "diagnostics": [d.to_json() for d in warns]}
    return out, warns


def dataclasses_replace(d: Diagnostic, file: str) -> Diagnostic:
    import dataclasses

    return dataclasses.replace(d, file=d.file or file)


def asset_stats_text(rep: dict, diags) -> str:
    from patina import cli

    lines = [f"{rep['file']}: atlas {rep['size']} x {rep['size']}, {rep['texel_density_px_per_m']:g} texels per "
             f"metre; numbers over the {rep['covered_texels']} texels inside UV islands (gutter left out)"]
    rt = rep.get("restricted_to")
    if rt:
        what = " and ".join(([f"parts {', '.join(rt['parts'])}"] if rt["parts"] else [])
                            + ([f"materials {', '.join(rt['materials'])}"] if rt["materials"] else []))
        lines.append(f"restricted to {what}: {rt['texels']} texels "
                     f"({100.0 * rt['texels'] / max(1, rep['covered_texels']):.1f}% of the mesh); values and the "
                     "layers' 'here' numbers count only those")
    body = cli.stats_text({"items": rep["items"], "layers": [], "size": rep["size"], "device": "",
                           "evaluate_ms": rep["evaluate_ms"]}, [])
    lines += body.splitlines()[:-1]
    if rep.get("height_range_mm"):
        lo, hi = rep["height_range_mm"]
        lines.append(f"material height {lo:.3f} .. {hi:.3f} mm")
    if rep.get("memory"):
        lines.append(rep["memory"])
    if rep["layers"]:
        lines.append("layers (share of the mesh's texels): covers = the layer's alpha (mask x opacity) summed, so "
                     "a texel at 0.5 counts half; any = alpha above 0; over half = alpha above 0.5 (compare with a "
                     "mask's 'share above'); visible = not overwritten by later layers in the channels it writes")
        for L in rep["layers"]:
            extra = (f"  any {L['any_pct']:7.3f}%" if "any_pct" in L else "") + \
                (f"  over half {L['over_half']:7.3f}%" if L.get("over_half") is not None else "")
            lines.append(f"  {L['name']:<14} {L['mode']:<12} covers {L['coverage']:7.3f}%{extra}  visible "
                         f"{L.get('visible', 0):7.3f}%  writes {', '.join(L.get('channels', [])) or 'nothing'}")
            if L.get("here"):
                h = L["here"]
                lines.append(f"  {'':<14} {'here':<12} covers {h['covers']:7.3f}%  any {h['any_pct']:7.3f}%  "
                             f"over half {h['over_half']:7.3f}%  (of the restricted texels)")
    s = rep.get("seams")
    if s:
        lines.append("seams (difference across a UV cut / within one texel, about 1 is seamless; flat = one "
                     "plain value inside the islands): " + seam_ratio_text(s))
        if s.get("smooth_ratio"):
            lines.append("  on smooth surfaces only: " + seam_ratio_text(s, smooth=True))
    if diags:
        lines.append(format_text(diags))
    lines.append(f"evaluate {rep['evaluate_ms']:.0f} ms, no image written")
    return "\n".join(lines)


def cmd_stats_asset(a) -> int:
    from patina.mesh import pipeline as PL
    from patina.mesh.cli_mesh import _fail

    if getattr(a, "device", None):
        import os

        os.environ["PATINA_DEVICE"] = a.device
    try:
        rep, diags = asset_stats_values(a.file, a.names, a.size, getattr(a, "above", None),
                                        parts=getattr(a, "parts", None), materials=getattr(a, "materials", None))
    except PL.PipelineError as e:
        return _fail(e.diagnostics, a, e.internal)
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False, default=float))
    else:
        print(asset_stats_text(rep, diags))
    return EXIT_OK


def cmd_render_asset(a) -> int:
    from patina.mesh import pipeline as PL
    from patina.mesh.cli_mesh import _fail

    try:
        st, res, warns = asset_material_state(a.file, a.size, use_cache=not getattr(a, "no_cache", False))
    except PL.PipelineError as e:
        return _fail(e.diagnostics, a, e.internal)
    p = Path(a.file)
    out = Path(a.o) if a.o else p.with_name(f"{p.stem}.render")
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for ch, img in channel_images(res).items():
        path = out / f"{p.stem}.{ch}.png"
        img.save(path, format="PNG")
        files.append(str(path))
    seams = seam_summary(st, res)
    if a.json:
        doc = to_json(warns)
        doc.update({"ok": True, "file": a.file, "out": str(out), "files": files, "size": st.size,
                    "material": {k: v for k, v in res.material.items() if k != "layers"},
                    "layers": res.material.get("layers", []), "seams": seams,
                    "timings_ms": {k: round(v, 1) for k, v in st.timings.items()}})
        print(json.dumps(doc, indent=2, default=float))
        return EXIT_OK
    if warns:
        print(format_text(warns), file=sys.stderr)
    for f in files:
        print(f"wrote {f}")
    for line in material_lines(st, res, seams):
        print(line)
    return EXIT_OK


__all__ = ["asset_material_state", "asset_stats_values", "asset_stats_text", "cmd_stats_asset", "cmd_render_asset", "channel_images", "seam_summary", "material_lines"]
