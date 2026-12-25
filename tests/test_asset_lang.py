"""Asset recipe language (no Blender): values, part naming, IR, and every mesh diagnostic with its span."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from patina.core.diagnostics import format_text
from patina.lang.asset import asset_hash, compile_asset, compile_asset_file, signature

ASSETS = Path(__file__).resolve().parent / "recipes_assets"


def comp(text: str):
    return compile_asset(text, "t.asset")


def codes(r) -> list[str]:
    return [d.code for d in r.diagnostics]


def one(r, code):
    ds = [d for d in r.diagnostics if d.code == code]
    assert ds, f"no {code} in:\n{format_text(r.diagnostics)}"
    return ds[0]


GOOD = '''
body = box(size=(0.6, 0.3, 0.2), anchor="bottom_center", bevel=0.004, material="paint")
lid = box(size=(0.6, 0.3, 0.05), material="steel", name="cover").at(0, 0, 0.2)
prop = mesh(parts=[body, lid])
'''


def test_good_asset_ir():
    r = comp(GOOD)
    assert r.ok and r.mesh_ok, format_text(r.diagnostics)
    assert r.ir["kind"] == "asset" and r.ir["wrap"] is False and r.ir["nodes"] == []
    parts = r.ir["mesh"]["parts"]
    assert [p["name"] for p in parts] == ["body", "cover"]          # name= wins over the variable
    body = parts[0]["shape"]
    assert body == {"op": "box", "args": {"size": [0.6, 0.3, 0.2], "anchor": "bottom_center", "bevel": 0.004,
                                          "segments": 2}, "material": "paint"}
    assert parts[1]["shape"]["xf"] == {"at": [0.0, 0.0, 0.2]}
    assert r.ir["mesh"]["edge_angle"] == 20.0
    assert r.part_spans["body"] == (4, 20, 4, 24)


def test_hash_ignores_comments_and_names():
    a = comp(GOOD)
    b = comp("# a comment\n" + GOOD.replace("prop", "crate"))
    assert a.mesh_hash == b.mesh_hash and asset_hash(a.ir) == asset_hash(b.ir)
    c = comp(GOOD.replace("0.004", "0.005"))
    assert c.mesh_hash != a.mesh_hash


def test_crate_and_barrel_compile():
    crate = compile_asset_file(ASSETS / "ammo_crate.asset")
    assert crate.mesh_ok
    assert [p["name"] for p in crate.ir["mesh"]["parts"]] == ["body", "lid", "ribs", "latch"]
    ribs = crate.ir["mesh"]["parts"][2]["shape"]
    assert [p["op"] for p in ribs["post"]] == ["array", "mirror"]
    latch = crate.ir["mesh"]["parts"][3]["shape"]
    assert latch["op"] == "extrude" and latch["material"] == "steel" and latch["xf"]["rotate"] == [90.0, 0.0, 0.0]
    assert crate.ir["mesh"]["bake"] == ["ao", "edge_convex", "edge_concave"]
    assert crate.ir["mesh"]["uv"] == {"resolution": 2048, "texel_density": None, "padding": 8}
    ribs_args = crate.ir["mesh"]["parts"][2]["shape"]["args"]
    assert ribs_args["anchor"] == "bottom_center"                    # the ribs sit on the body
    barrel = compile_asset_file(ASSETS / "barrel.asset")
    assert barrel.ok, format_text(barrel.diagnostics)


def test_texture_side_compiles_to_an_atlas_material():
    """The crate's texture half compiles: mesh maps, 3D noise, triplanar and an atlas material."""
    r = compile_asset_file(ASSETS / "ammo_crate.asset")
    assert r.mesh_ok
    assert not [d for d in r.diagnostics if d.is_error], format_text(r.diagnostics)   # all of it compiles
    assert r.ir["export"]["replaces"] == "mesh_683E86E4F49FBCCE"
    nodes = r.ir["nodes"]
    types = [n["type"] for n in nodes]
    maps = sorted((n["params"]["map"], n["params"].get("select")) for n in nodes if n["type"] == "mesh_map")
    assert maps == [("ao", None), ("edge_convex", None), ("material_mask", "steel"), ("normal_ws", None),
                    ("position", None)]                         # each map once, however often it is read
    srcs = [n["params"] for n in nodes if n["type"] == "triplanar_source"]
    assert srcs == [{"path": "tiles/olive_paint.pat", "scale": 0.5}, {"path": "tiles/bare_steel.pat", "scale": 0.5}]
    assert types.count("triplanar_sample") == 8 and "fbm3d" in types
    mat = next(n for n in nodes if n["type"] == "material")
    assert mat["params"]["wrap"] is False                        # an asset's material is an atlas material
    assert set(r.ir["outputs"]) >= {"albedo", "normal", "height", "roughness", "metallic", "ao"}


def test_unbaked_map_and_bad_bake():
    r = comp(GOOD.replace("mesh(parts=[body, lid])", "mesh(parts=[body, lid], bake=[\"ao\"])") +
             "x = prop.edge_convex\ny = prop.normal_ws\n")
    d = one(r, "E410")
    assert "edge_convex" in d.message and 'bake=[...]' in d.hint
    assert r.mesh_ok
    r = comp(GOOD.replace("mesh(parts=[body, lid])", 'mesh(parts=[body, lid], bake=["aoo", "position"])'))
    ds = [d for d in r.diagnostics if d.code == "E410"]
    assert len(ds) == 2 and "did you mean 'ao'" in ds[0].hint and "always exists" in ds[1].message


def test_part_and_material_masks():
    r = comp(GOOD + 'a = prop.part_mask("cover")\nb = prop.material_mask("steel")\n')
    assert r.ok, format_text(r.diagnostics)
    r = comp(GOOD + 'a = prop.part_mask("lid")\nb = prop.material_mask("stel")\n')
    d = one(r, "E401")
    assert d.span == (5, 20, 5, 25) and "body, cover" in d.hint and d.data["valid"] == ["body", "cover"]
    d = one(r, "E403")
    assert "did you mean 'steel'" in d.hint
    assert r.mesh_ok                       # a bad mask name does not stop `patina mesh`


def test_part_name_rules():
    r = comp('prop = mesh(parts=[box(size=(1, 1, 1))])\n')
    d = one(r, "E404")
    assert d.span == (1, 20, 1, 39)
    r = comp('a = box()\nb = box(name="a")\nprop = mesh(parts=[a, b])\n')
    assert one(r, "E405").data == {"name": "a"}
    r = comp('a = box(name="1st")\nprop = mesh(parts=[a])\n')
    one(r, "E406")
    r = comp('a = box(material="bad name")\nprop = mesh(parts=[a])\n')
    one(r, "E406")
    r = comp('prop = mesh(parts=[box(name="solo")])\n')
    assert r.ok and r.ir["mesh"]["parts"][0]["name"] == "solo"


def test_profiles():
    r = comp('p = extrude(polyline([(0, 0), (1, 0), (1, 1)]), depth=0.1)\nprop = mesh(parts=[p])\n')
    one(r, "E407")
    r = comp('p = lathe(polyline([(0, 0), (-0.1, 0.5), (0, 1)]))\nprop = mesh(parts=[p])\n')
    assert "negative" in one(r, "E407").message
    r = comp('p = extrude(polygon([(0, 0), (1, 0), (2, 0)]), depth=0.1)\nprop = mesh(parts=[p])\n')
    one(r, "E407")
    r = comp('p = extrude(rounded_rect(size=(0.04, 0.06), r=0.004, segments=2), depth=0.004)\n'
             'q = sweep(circle(r=0.01, segments=8), path=[(0, 0, 0), (0, 0, 1)])\nprop = mesh(parts=[p, q])\n')
    assert r.ok
    pts = r.ir["mesh"]["parts"][0]["shape"]["args"]["profile"]["points"]
    assert len(pts) == 12 and [0.02, -0.026] in pts and [0.016, -0.03] in pts
    r = comp('p = extrude(rounded_rect(size=(0.04, 0.06), r=0.03), depth=0.004)\nprop = mesh(parts=[p])\n')
    one(r, "E205")


def test_transforms():
    r = comp('a = box().at(1, 2, 3).rotate(0, 0, 45).scale(2)\nprop = mesh(parts=[a])\n')
    assert r.ir["mesh"]["parts"][0]["shape"]["xf"] == {"at": [1.0, 2.0, 3.0], "rotate": [0.0, 0.0, 45.0],
                                                      "scale": [2.0, 2.0, 2.0]}
    r = comp('a = box().at(1, 2, 3).at(0, 0, 1)\nprop = mesh(parts=[a])\n')
    assert one(r, "E408").span == (1, 5, 1, 34)
    r = comp('a = box().mirror("xx")\nprop = mesh(parts=[a])\n')
    one(r, "E205")
    r = comp('a = box().array(count=0, step=(1, 0, 0))\nprop = mesh(parts=[a])\n')
    one(r, "E205")
    r = comp('a = box().array(3, (1, 0, 0)).mirror("x").array(2, step=(0, 0, 1))\nprop = mesh(parts=[a])\n')
    assert [p["op"] for p in r.ir["mesh"]["parts"][0]["shape"]["post"]] == ["array", "mirror", "array"]
    # a base shape is not changed by a transformed copy
    r = comp('a = box()\nb = a.at(1, 0, 0)\nprop = mesh(parts=[a, b])\n')
    assert "xf" not in r.ir["mesh"]["parts"][0]["shape"]


def test_combiners_and_materials_order():
    r = comp('a = box(material="paint")\nh = cylinder(radius=0.1, height=2, material="steel").at(0, 0, -1)\n'
             'c = bevel(boolean(a, h), width=0.01)\nd = subdivide(c, levels=2)\nprop = mesh(parts=[d])\n')
    assert r.ok, format_text(r.diagnostics)
    sh = r.ir["mesh"]["parts"][0]["shape"]
    assert sh["op"] == "subdivide" and sh["inputs"][0]["op"] == "bevel"
    assert sh["inputs"][0]["inputs"][0]["args"] == {"operation": "difference", "solver": "manifold"}


def test_mesh_diagnostics():
    assert "E409" in codes(comp('a = box()\n'))
    r = comp('a = box()\np = mesh(parts=[a])\nq = mesh(parts=[a])\n')
    assert one(r, "E409").span[0] == 3
    one(comp('p = mesh(parts=[])\n'), "E409")
    one(comp('p = mesh(parts=box())\n'), "E409")


def test_argument_diagnostics():
    r = comp('a = box(sise=(1, 1, 1))\nprop = mesh(parts=[a])\n')
    d = one(r, "E202")
    assert "did you mean 'size'" in d.hint and "box(size=(1, 1, 1)" in d.hint
    one(comp('a = extrude(circle(r=0.1))\nprop = mesh(parts=[a])\n'), "E203")
    one(comp('a = box(size=(1, 1, -1))\nprop = mesh(parts=[a])\n'), "E205")
    one(comp('a = box(size=(1, 1))\nprop = mesh(parts=[a])\n'), "E204")
    one(comp('a = box(anchor="bottom")\nprop = mesh(parts=[a])\n'), "E205")
    one(comp('a = cylinder(segments=2.5)\nprop = mesh(parts=[a])\n'), "E206")
    one(comp('a = box(bevel=0.6)\nprop = mesh(parts=[a])\n'), "E205")
    d = one(comp('a = boks()\nprop = mesh(parts=[a])\n'), "E201")
    assert "'box'" in d.hint
    one(comp('a = box() + 1\nprop = mesh(parts=[a])\n'), "E204")
    one(comp('a = box(1, 2, 3, 4, 5, 6, 7)\nprop = mesh(parts=[a])\n'), "E213")
    one(comp('a = box(size=(1, 1, 1 / 0))\nprop = mesh(parts=[a])\n'), "E210")


def test_whitelist_still_applies():
    r = comp('import os\nprop = mesh(parts=[box(name="a")])\n')
    assert codes(r) == ["E101"]


def test_defs():
    r = comp('def plank(z, w=0.1):\n    return box(size=(1, w, 0.02)).at(0, 0, z)\n'
             'p1 = plank(0)\np2 = plank(0.1, w=0.2)\nprop = mesh(parts=[p1, p2])\n')
    assert r.ok, format_text(r.diagnostics)
    assert r.ir["mesh"]["parts"][1]["shape"]["args"]["size"] == [1.0, 0.2, 0.02]
    r = comp('def f(x):\n    return f(x)\na = f(1)\nprop = mesh(parts=[box(name="b")])\n')
    one(r, "E215")


def test_signature_text():
    assert signature("box") == ('box(size=(1, 1, 1), anchor="center", bevel=0, segments=2, '
                                'material="default", name=None)')
    assert signature("extrude").startswith("extrude(profile, depth")


@pytest.mark.parametrize("name", ["ammo_crate", "barrel", "sample_box2"])
def test_cli_check(name, capsys):
    from patina.cli import main

    code = main(["check", str(ASSETS / f"{name}.asset")])
    out = capsys.readouterr().out
    assert code == 0 and out.startswith("ok: ") and "asset" in out    # the whole crate compiles


def test_cli_check_json(capsys):
    from patina.cli import main

    assert main(["check", str(ASSETS / "ammo_crate.asset"), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] is True and doc["ir_hash"] and not [d for d in doc["diagnostics"] if d["code"][0] == "E"]


def test_cli_mesh_refuses_broken_mesh(capsys):

    rec = ASSETS / "sample_box2.asset"
    text = rec.read_text().replace("material=\"steel\")", "material=\"steel\", sise=1)")
    from patina.lang.asset import compile_asset

    assert not compile_asset(text, "x.asset").mesh_ok


# --------------------------------------------------------------------------- the texture half


MAT = GOOD.replace('prop = mesh(parts=[body, lid])', 'prop = mesh(parts=[body, lid], bake=["ao"])')


def test_atlas_material_rules():
    r = comp(MAT + 'material(base=surface(albedo="#808080"), relief=0.02)\n')
    assert one(r, "E301").span[0] == 5 and r.mesh_ok
    r = comp(MAT + 'material(base=surface(albedo="#808080"), wrap=True)\n')
    one(r, "E302")
    r = comp(MAT + 'material(base=surface(albedo="#808080", height=fbm3d(prop.position)))\n')
    assert r.ok, format_text(r.diagnostics)
    assert next(n for n in r.ir["nodes"] if n["type"] == "material")["params"]["wrap"] is False


def test_2d_generators_warn_in_an_atlas_material():
    r = comp(MAT + 'g = perlin(freq=4)\nn = fbm3d(prop.position)\nw = white_noise()\n'
                   'material(base=surface(albedo="#808080", roughness=g * n * w))\n')
    assert r.ok
    ws = [d for d in r.diagnostics if d.code == "W310"]
    assert len(ws) == 1 and "perlin()" in ws[0].message and ws[0].span[0] == 5


def test_mesh_maps_and_masks():
    r = comp(MAT + 'm = prop.part_mask("cover") * prop.material_mask("paint") * prop.ao\n'
                   'material(base=surface(albedo="#808080", roughness=m))\n')
    assert r.ok, format_text(r.diagnostics)
    got = {(n["params"]["map"], n["params"].get("select")) for n in r.ir["nodes"] if n["type"] == "mesh_map"}
    assert got == {("part_mask", "cover"), ("material_mask", "paint"), ("ao", None)}


def test_mesh_map_errors_are_reported_once():
    r = comp(MAT + 'm = prop.edge_convex + prop.part_mask("lidd")\n'
                   'material(base=surface(albedo="#808080", roughness=m))\n')
    assert codes(r).count("E410") == 1 and codes(r).count("E401") == 1, format_text(r.diagnostics)
    assert r.mesh_ok


def test_triplanar_calls():
    r = comp(MAT + 'p = triplanar("tiles/paint.pat", prop.position, prop.normal_ws, scale=0.25, sharpness=8)\n'
                   'material(base=p)\n')
    assert r.ok, format_text(r.diagnostics)
    tp = [n for n in r.ir["nodes"] if n["type"] == "triplanar_sample"]
    assert len(tp) == 4 and all(n["params"] == {"scale": 0.25, "sharpness": 8.0} for n in tp)
    r = comp(MAT + 'p = triplanar("paint.png", prop.position, prop.normal_ws)\nmaterial(base=p)\n')
    assert one(r, "E205").span[0] == 5
    r = comp(MAT + 'p = triplanar("a.pat", prop.position)\nmaterial(base=p)\n')
    one(r, "E203")
    r = comp(MAT + 'p = triplanar("a.pat", prop, prop.normal_ws)\nmaterial(base=p)\n')
    one(r, "E204")


def test_texture_errors_do_not_block_the_mesh():
    r = comp(MAT + 'x = fbm3d(prop.position, scalee=4)\n')
    assert not r.ok and r.mesh_ok and one(r, "E202")
    assert r.texture_side(one(r, "E202"))
