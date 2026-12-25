"""use("file.pat"): a recipe takes over the names set in another file of its folder (patina/lang/use.py)."""

from patina.lang import compile_file, compile_recipe
from patina.lang.use import flatten

MEASURED = '''# measured
m_tone = by_place(kind="brightness", values="""
x3340
x5560
""")
m_other = by_place(values="0.1 0.2")
def twice(x): return x * 2
'''
RECIPE = '''use("wall.measured.pat")
n = fbm(freq=4)
material(base=surface(albedo=ramp(n, ["#333333", "#999999"]) * twice(m_tone), roughness=0.8, height=n))
'''


def _write(tmp_path, measured=MEASURED, recipe=RECIPE):
    (tmp_path / "wall.measured.pat").write_text(measured)
    f = tmp_path / "wall.pat"
    f.write_text(recipe)
    return f


def _codes(res):
    return [d.code for d in res.diagnostics]


def test_names_are_there_and_unused_ones_are_not_reported(tmp_path):
    f = _write(tmp_path)
    res = compile_file(f, require_material=True)
    assert res.ok, res.diagnostics
    assert "W272" not in _codes(res)


def test_same_result_as_the_text_in_place(tmp_path):
    f = _write(tmp_path)
    whole = flatten(RECIPE, tmp_path)
    assert "use(" not in whole and "m_tone = by_place" in whole
    a, b = compile_file(f), compile_recipe(whole)
    assert b.ok and len(a.ir["nodes"]) == len(b.ir["nodes"])
    strip = lambda ir: sorted((n["type"], str(n["params"])) for n in (ir["nodes"] if isinstance(ir["nodes"], list) else ir["nodes"].values()))
    assert strip(a.ir) == strip(b.ir)


def test_error_inside_the_used_file_names_that_file(tmp_path):
    res = compile_file(_write(tmp_path, measured="a = 1\nclass B: pass\n"))
    d = [d for d in res.diagnostics if d.code == "E101"][0]
    assert d.file.endswith("wall.measured.pat") and d.span[0] == 2


def test_only_files_of_the_folder(tmp_path):
    (tmp_path / "secret.txt").write_text("a = 1")
    (tmp_path / "in").mkdir()
    (tmp_path / "up.pat").write_text("a = 1")
    for name in ("../up.pat", str(tmp_path / "up.pat"), "secret.txt", "missing.pat"):
        f = tmp_path / "in" / "r.pat"
        f.write_text(f'use("{name}")\nx = fbm(freq=4)\n')
        assert _codes(compile_file(f)) == ["E107"], name


def test_no_use_and_no_material_inside_a_used_file(tmp_path):
    for bad in ('use("wall.pat")\n', 'material(base=surface(albedo="#333333", roughness=0.8))\n'):
        assert "E107" in _codes(compile_file(_write(tmp_path, measured=MEASURED + bad)))


def test_plain_text_has_no_folder():
    res = compile_recipe(RECIPE)
    assert _codes(res)[0] == "E107" and "folder" in res.diagnostics[0].message


def test_bad_table_is_explained(tmp_path):
    res = compile_file(_write(tmp_path, measured=MEASURED.replace("x5560", "x556")))
    d = [d for d in res.diagnostics if d.code == "E205"][0]
    assert "row 2" in d.message or "row 3" in d.message
