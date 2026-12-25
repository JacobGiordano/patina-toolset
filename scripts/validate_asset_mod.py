"""Open an exported asset mod (``patina export FILE.asset``) with a real USD parser and walk it the way the Remix
runtime's mod loader does. Prints one JSON document; exit 0 when no problem was found, 1 otherwise.

Runs with the pxr bundled with Blender (usd-core is not a patina dependency):

    toolchain/blender-5.2.6-linux-x64/5.2/python/bin/python3.13 -I \
        scripts/validate_asset_mod.py OUT_DIR [--arrays]

What it checks, each from the runtime's source:
- mod.usda composes; /RootNode/meshes children are named mesh_<hex> (getModelHash) and carry
  ``int preserveOriginalDrawCall = 0`` (preserveGameObject), so the game mesh is replaced, not kept.
- Every Mesh under a mesh_<HASH> (processReplacementRecursive walks all active descendants): points
  (float3), faceVertexCounts, faceVertexIndices, an authored orientation "rightHanded", an authored doubleSided,
  the ``normals`` attribute (normal3f, vertex or faceVarying interpolation, right element count) and the first
  of the loader's UV primvar names (float2, vertex or faceVarying), no ``primvars:normals`` (ignored by the loader).
- Its transform relative to /RootNode/meshes (the runtime's replacementToObject).
- The bound material (ComputeBoundMaterial, mesh and GeomSubsets): a Material with a Shader child using
  AperturePBR_Opacity, a key that is not a hex name (getMaterialHash), every texture a DDS file that resolves
  (AssetDataManager loads only DDS), normal encoding 0 (octahedral).
- GeomSubsets: face elements that cover every face exactly once (the loader drops faces no subset holds).
With ``--arrays`` the JSON also carries points, normals, st, indices and the transform, for the numpy checks.
"""
import json
import re
import sys
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom, UsdShade

UV_NAMES = ("primvars:st", "primvars:uv", "primvars:st0", "primvars:st1", "primvars:st2", "primvars:UVMap")


def named_hash(name, prefix):
    if not name.startswith(prefix):
        return 0
    m = re.match(r"\s*[+-]?(?:0[xX])?([0-9A-Fa-f]*)", name[len(prefix):])
    return int(m.group(1)[:16], 16) if m and m.group(1) else 0


def check_material(mat_prim, problems, where):
    info = {"path": str(mat_prim.GetPath()), "name": mat_prim.GetName()}
    info["named_key"] = named_hash(mat_prim.GetName(), "mat_")
    if info["named_key"]:
        problems.append(f"{where}: material {mat_prim.GetName()} parses as key {info['named_key']:#x} "
                        "(the runtime would key it by that number, not its path)")
    if mat_prim.GetTypeName() != "Material":
        problems.append(f"{where}: bound prim {info['path']} is a {mat_prim.GetTypeName()}, not a Material")
    shader = mat_prim.GetChild("Shader")
    if not shader or not shader.IsA(UsdShade.Shader):
        problems.append(f"{where}: {info['path']} has no Shader child")
        return info
    src = shader.GetAttribute("info:mdl:sourceAsset").Get()
    sub = shader.GetAttribute("info:mdl:sourceAsset:subIdentifier").Get()
    info["source_asset"] = src.path if src else None
    info["sub_identifier"] = sub
    if not src or "AperturePBR_Opacity.mdl" not in src.path or sub != "AperturePBR_Opacity":
        problems.append(f"{where}: shader is not AperturePBR_Opacity ({src}, {sub})")
    tex = {}
    sh = UsdShade.Shader(shader)
    for inp in sh.GetInputs():
        v = inp.Get()
        if isinstance(v, Sdf.AssetPath):
            ok = bool(v.resolvedPath) and Path(v.resolvedPath).is_file()
            tex[inp.GetBaseName()] = {"path": v.path, "resolved": v.resolvedPath, "exists": ok}
            if not ok:
                problems.append(f"{where}: texture {inp.GetBaseName()} does not resolve ({v.path})")
            if not v.path.lower().endswith(".dds"):
                problems.append(f"{where}: texture {inp.GetBaseName()} is not DDS ({v.path}); the runtime loads "
                                "only DDS")
    info["textures"] = tex
    enc = sh.GetInput("encoding")
    info["encoding"] = enc.Get() if enc else None
    if "normalmap_texture" in tex and info["encoding"] != 0:
        problems.append(f"{where}: normal map encoding {info['encoding']} (0 = octahedral expected)")
    for k in ("displace_in", "displace_out"):
        i = sh.GetInput(k)
        info[k] = i.Get() if i else None
    return info


def primvar_info(attr, n_points, n_face_vertices, problems, where, kind, width):
    pv = UsdGeom.Primvar(attr)
    interp = pv.GetInterpolation()
    authored = attr.HasMetadata("interpolation")
    val = pv.ComputeFlattened()
    count = len(val) if val is not None else 0
    tn = str(attr.GetTypeName())
    info = {"name": attr.GetName(), "type": tn, "interpolation": interp, "interpolation_authored": authored,
            "count": count, "indexed": pv.IsIndexed()}
    if not authored:
        problems.append(f"{where}: {attr.GetName()} has no authored interpolation (it would be constant)")
    if interp == "vertex" and count != n_points:
        problems.append(f"{where}: {attr.GetName()} has {count} values for {n_points} points")
    if interp == "faceVarying" and count != n_face_vertices:
        problems.append(f"{where}: {attr.GetName()} has {count} values for {n_face_vertices} face vertices")
    if interp not in ("vertex", "faceVarying", "varying"):
        problems.append(f"{where}: {attr.GetName()} interpolation {interp}")
    if not tn.startswith(kind) or (val is not None and count and len(val[0]) != width):
        problems.append(f"{where}: {attr.GetName()} type {tn}")
    return info, val


def main():
    out = Path(sys.argv[1])
    arrays = "--arrays" in sys.argv
    problems = []
    report = {"mod": str(out / "mod.usda"), "meshes": []}
    stage = Usd.Stage.Open(str(out / "mod.usda"))
    if stage is None:
        print(json.dumps({"problems": ["mod.usda does not open"]}))
        return 1
    errs = stage.GetCompositionErrors() if hasattr(stage, "GetCompositionErrors") else []
    report["composition_errors"] = [str(e) for e in errs]
    problems += [f"composition: {e}" for e in errs]
    report["upAxis"] = UsdGeom.GetStageUpAxis(stage)
    report["metersPerUnit"] = UsdGeom.GetStageMetersPerUnit(stage)
    section = stage.GetPrimAtPath("/RootNode/meshes")
    if not section:
        problems.append("no /RootNode/meshes")
        print(json.dumps(dict(report, problems=problems), indent=1))
        return 1
    xc = UsdGeom.XformCache()
    for child in section.GetFilteredChildren(Usd.PrimIsActive):
        h = named_hash(child.GetName(), "mesh_")
        entry = {"prim": str(child.GetPath()), "hash": f"{h:016X}", "meshes": []}
        if not re.fullmatch(r"mesh_[0-9A-F]{16}", child.GetName()) or h == 0:
            problems.append(f"{child.GetPath()}: name is not mesh_<16 upper-case hex>")
        a = child.GetAttribute("preserveOriginalDrawCall")
        entry["preserveOriginalDrawCall"] = a.Get() if a else None
        entry["preserve_type"] = str(a.GetTypeName()) if a else None
        if not a or a.Get() != 0 or str(a.GetTypeName()) != "int":
            problems.append(f"{child.GetPath()}: needs int preserveOriginalDrawCall = 0")
        for prim in Usd.PrimRange(child, Usd.PrimIsActive):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            where = str(prim.GetPath())
            mesh = UsdGeom.Mesh(prim)
            m = {"prim": where}
            pts = mesh.GetPointsAttr().Get()
            counts = mesh.GetFaceVertexCountsAttr().Get()
            idx = mesh.GetFaceVertexIndicesAttr().Get()
            m["points_type"] = str(mesh.GetPointsAttr().GetTypeName())
            m["n_points"], m["n_faces"] = len(pts or []), len(counts or [])
            if not pts or not counts or not idx:
                problems.append(f"{where}: points or faces missing")
                continue
            m["all_triangles"] = all(c == 3 for c in counts)
            if not m["all_triangles"]:
                problems.append(f"{where}: faces other than triangles")
            ori = mesh.GetOrientationAttr()
            m["orientation"] = ori.Get()
            m["orientation_authored"] = ori.HasAuthoredValue()
            if not ori.HasAuthoredValue() or ori.Get() != "rightHanded":
                problems.append(f"{where}: orientation must be authored rightHanded")
            ds = mesh.GetDoubleSidedAttr()
            m["doubleSided"] = ds.Get()
            m["doubleSided_authored"] = ds.HasAuthoredValue()
            if not ds.HasAuthoredValue():
                problems.append(f"{where}: doubleSided is not authored")
            m["subdivisionScheme"] = mesh.GetSubdivisionSchemeAttr().Get()
            if m["subdivisionScheme"] != "none":
                problems.append(f"{where}: subdivisionScheme {m['subdivisionScheme']}")
            if prim.HasAttribute("primvars:normals"):
                problems.append(f"{where}: primvars:normals is ignored by the runtime; author normals")
            nattr = mesh.GetNormalsAttr()
            if not nattr.HasValue():
                problems.append(f"{where}: no normals")
                nval = None
            else:
                m["normals"], nval = primvar_info(nattr, len(pts), len(idx), problems, where, "normal3f", 3)
            uv_attr = next((prim.GetAttribute(n) for n in UV_NAMES if prim.HasAttribute(n)
                            and prim.GetAttribute(n).HasValue()), None)
            if uv_attr is None:
                problems.append(f"{where}: no UV primvar the loader reads ({', '.join(UV_NAMES)})")
                stv = None
            else:
                m["uv"], stv = primvar_info(uv_attr, len(pts), len(idx), problems, where, "texCoord2f", 2)
            xf = xc.ComputeRelativeTransform(prim, section)[0]
            m["relative_transform"] = [list(r) for r in xf]
            bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            m["material"] = check_material(bound.GetPrim(), problems, where) if bound else None
            subs = [UsdGeom.Subset(c) for c in prim.GetFilteredChildren(Usd.PrimIsActive) if c.IsA(UsdGeom.Subset)]
            m["subsets"] = []
            if subs:
                seen = [0] * len(counts)
                for s in subs:
                    ind = list(s.GetIndicesAttr().Get() or [])
                    sb = UsdShade.MaterialBindingAPI(s.GetPrim()).ComputeBoundMaterial()[0]
                    m["subsets"].append({"prim": str(s.GetPath()), "elementType": s.GetElementTypeAttr().Get(),
                                         "familyName": s.GetFamilyNameAttr().Get(), "faces": len(ind),
                                         "material": str(sb.GetPath()) if sb else None})
                    if s.GetElementTypeAttr().Get() != "face":
                        problems.append(f"{s.GetPath()}: elementType must be face")
                    if not sb:
                        problems.append(f"{s.GetPath()}: no bound material")
                    for f in ind:
                        if 0 <= f < len(seen):
                            seen[f] += 1
                if any(c != 1 for c in seen):
                    problems.append(f"{where}: subsets do not hold every face exactly once")
            elif not bound:
                problems.append(f"{where}: no material bound")
            if arrays:
                m["arrays"] = {"points": [list(p) for p in pts], "faceVertexIndices": list(idx),
                               "normals": [list(n) for n in nval] if nval is not None else None,
                               "st": [list(s) for s in stv] if stv is not None else None}
            entry["meshes"].append(m)
        if not entry["meshes"]:
            problems.append(f"{child.GetPath()}: no mesh under the replacement")
        report["meshes"].append(entry)
    report["problems"] = problems
    print(json.dumps(report, indent=1, default=str))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
