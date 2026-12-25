"""Open an exported Remix folder with a real USD parser (pxr) and check the material.

Uses the pxr bundled with Blender (usd-core is not installed system-wide):

    toolchain/blender-5.2.6-linux-x64/5.2/python/bin/python3.13 -I \
        scripts/validate_export_usd.py OUT_DIR

Checks material.usda and mod.usda: both compose, the shader is AperturePBR_Opacity, every texture
input resolves to an existing file, encoding and displacement values are present. Exit 0 when
everything is fine, 1 with a list of problems otherwise.
"""
import sys
from pathlib import Path

from pxr import Sdf, Usd, UsdShade


def check(stage_path: Path, mat_path: str, problems: list) -> None:
    stage = Usd.Stage.Open(str(stage_path))
    if stage is None:
        problems.append(f"{stage_path}: does not open")
        return
    prim = stage.GetPrimAtPath(mat_path)
    if not prim or not prim.IsA(UsdShade.Material):
        problems.append(f"{stage_path}: no Material at {mat_path}")
        return
    mat = UsdShade.Material(prim)
    out = mat.GetSurfaceOutput("mdl")
    src = out.GetConnectedSources()[0] if out else []
    if not src:
        problems.append(f"{mat_path}: mdl surface output is not connected")
    shader = UsdShade.Shader(prim.GetChild("Shader"))
    sub = shader.GetPrim().GetAttribute("info:mdl:sourceAsset:subIdentifier").Get()
    if sub != "AperturePBR_Opacity":
        problems.append(f"{mat_path}: subIdentifier {sub!r}")
    n_tex = 0
    for inp in shader.GetInputs():
        v = inp.Get()
        if isinstance(v, Sdf.AssetPath):
            n_tex += 1
            if not v.resolvedPath or not Path(v.resolvedPath).is_file():
                problems.append(f"{mat_path}: {inp.GetBaseName()} does not resolve ({v.path})")
    if n_tex == 0:
        problems.append(f"{mat_path}: no texture inputs")
    if shader.GetInput("normalmap_texture") and shader.GetInput("encoding").Get() is None:
        problems.append(f"{mat_path}: normal map without encoding")
    if shader.GetInput("height_texture"):
        if shader.GetInput("displace_in").Get() is None or shader.GetInput("displace_out").Get() != 0.0:
            problems.append(f"{mat_path}: height map without displace_in / displace_out 0")
    print(f"{stage_path.name}: {mat_path} ok, {n_tex} textures")


def main() -> int:
    out = Path(sys.argv[1])
    problems: list = []
    layer = Sdf.Layer.FindOrOpen(str(out / "material.usda"))
    names = [p.name for p in layer.GetPrimAtPath("/Looks").nameChildren]
    check(out / "material.usda", f"/Looks/{names[0]}", problems)
    mod = Sdf.Layer.FindOrOpen(str(out / "mod.usda"))
    keys = [p.name for p in mod.GetPrimAtPath("/RootNode/Looks").nameChildren]
    check(out / "mod.usda", f"/RootNode/Looks/{keys[0]}", problems)
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
