"""The shipped asset recipes (presets/assets/): each one compiles, builds with zero UV overlap and a
game-sized triangle count, renders its atlas material without seams on smooth surfaces, and exports a
Remix mod plus a GLB. Also the split_vec3 / vec3 nodes the recipes use for world-space masks.

Needs the pinned Blender ; skipped without it.
"""

from __future__ import annotations


import numpy as np
import pytest

from mesh_helpers import ROOT, blender_or_skip, cache_dir  # noqa: F401
from patina.lang.asset import compile_asset

LIB = ROOT / "presets" / "assets"
SIZE = 1024
BAKES = ("ao", "edge_convex", "edge_concave")
# recipe: (most triangles, parts that must exist, material slots)
RECIPES = {
    "crate": (6000, {"body", "lid", "handle", "latch_plate"}, {"paint", "steel"}),
    "barrel": (8000, {"drum", "cap_big", "cap_small"}, {"paint", "steel"}),
    "pipe": (10000, {"spool", "stub", "blind", "gaskets", "heads_ra", "nuts_lb"}, {"paint", "gasket", "bolt"}),
}


@pytest.fixture(scope="module")
def worker(cache_dir):  # noqa: F811
    blender_or_skip()
    from patina.mesh.client import Worker

    w = Worker()
    w.start()
    yield w
    w.close()


@pytest.fixture(scope="module")
def states(worker):
    from patina.mesh.pipeline import prepare_file

    return {name: prepare_file(str(LIB / f"{name}.asset"), size=SIZE, bakes=BAKES, worker=worker)
            for name in RECIPES}


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_recipe_compiles_clean(name):
    path = LIB / f"{name}.asset"
    r = compile_asset(path.read_text(), str(path))
    errors = [d for d in r.diagnostics if d.is_error]
    assert not errors, [str(d) for d in errors]


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_recipe_builds_a_game_prop(states, name):
    st = states[name]
    max_tris, parts, materials = RECIPES[name]
    assert 500 < st.mesh.n_triangles <= max_tris
    assert parts <= set(st.mesh.parts) and set(st.mesh.materials) == materials
    assert st.maps.overlap_texels == 0
    stats = st.build.summary()
    assert stats["degenerate_triangles"] == 0
    lo, hi = st.mesh.position.min(0), st.mesh.position.max(0)
    assert 0.2 < float((hi - lo).max()) < 1.5                      # real-world metres, prop sized


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_recipe_material_is_seamless(states, name):
    from patina.tex.atlas import evaluate_asset
    from patina.tex.seams import seam_report

    st = states[name]
    res = evaluate_asset(st)
    f = res.fields
    for ch in ("albedo", "roughness", "metallic", "height", "normal"):
        assert np.isfinite(f[ch]).all(), ch
    cov = np.asarray(st.maps["coverage"]) > 0.99
    rough = f["roughness"][cov]
    assert 0.25 < float(rough.mean()) < 0.85 and float(rough.std()) > 0.04       # not one flat value
    # every UV cut: colour steps on creases are allowed (AO dirt, a triplanar face change), the relief is not
    rep = seam_report(st.mesh, f, st.size)
    assert rep["channels"]["normal_edge_slope"]["ratio"] < 2.0, rep["channels"]
    assert rep["channels"]["height"]["ratio"] < 2.5, rep["channels"]
    assert rep["channels"]["albedo"]["ratio"] < 6.0, rep["channels"]
    # cuts across smooth surfaces (barrel and pipe bodies; the crate's cuts all lie on creases): about 1
    angle = float(st.ir["mesh"].get("edge_angle", 20.0))
    smooth = seam_report(st.mesh, f, st.size, max_angle=angle)
    if name != "crate":
        assert smooth["checked"] > 100
    for ch, v in smooth["channels"].items():
        assert v["ratio"] < 1.8, (ch, smooth["channels"])


@pytest.mark.parametrize("name", sorted(RECIPES))
def test_recipe_exports(cache_dir, worker, name):  # noqa: F811
    from patina.export.asset import export_asset

    # 512: at 256 the finest scuffs fall under a texel and W212 (hidden layer) fires
    out = cache_dir / "export" / name                      # inside out/, removed with the cache
    r = export_asset(LIB / f"{name}.asset", out, size=512, worker=worker)
    files = {str(f.path.relative_to(out)) for f in r.files}
    for want in ("mod.usda", "asset.usda", "material.usda", f"{name}.glb", "export.json",
                 f"textures/{name}_albedo.dds", f"textures/{name}_normal.dds", f"textures/{name}_roughness.dds"):
        assert want in files, sorted(files)
    # library recipes replace no particular game mesh (W614: placeholder hash); nothing else to warn about
    # beyond island density spread (W320)
    codes = {w["code"] if isinstance(w, dict) else w.code for w in r.warnings}
    assert codes <= {"W614", "W320"}, r.warnings


def test_split_vec3_and_vec3_in_an_asset(states):
    """split_vec3(prop.position).z is the position map's z; vec3 rebuilds the position exactly."""
    import dataclasses

    from patina.tex.atlas import evaluate_asset

    st = states["crate"]
    src = (LIB / "crate.asset").read_text()
    head = src[:src.index("# ---- mesh-space helpers")]
    text = head + ("P = split_vec3(prop.position)\nz = P.z\nback = vec3(P.x, P.y, P.z)\n"
                   "material(base=surface(albedo=mix(\"#202020\", \"#e0e0e0\", P.z), roughness=0.5))\n")
    r = compile_asset(text, str(LIB / "crate.asset"))
    assert not [d for d in r.diagnostics if d.is_error], r.diagnostics
    res = evaluate_asset(dataclasses.replace(st, ir=r.ir), outputs=["z", "back"])
    pos = np.asarray(st.maps["position"])
    cov = np.asarray(st.maps["coverage"]) > 0
    np.testing.assert_array_equal(res.fields["z"][cov], pos[..., 2][cov])
    np.testing.assert_array_equal(res.fields["back"][..., :3][cov], pos[..., :3][cov])
