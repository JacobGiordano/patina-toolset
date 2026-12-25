"""Registry declaration rules (internals 2) and the generated prelude."""

import re

import pytest

from patina.core import registry as R
from patina.core.registry import (
    Color, ColorParam, Enum, Float, Gray, Int, Length, Registry, RegistryError, Seed,
    WGSL_DIR, get_registry,
)


def test_public_api_shape():
    reg = get_registry()
    assert {"perlin", "levels", "blur", "const_gray", "const_color"} <= set(reg.names())
    d = reg.lookup("levels")
    assert reg.lookup("nope") is None
    assert [p.name for p in d.params] == ["in_lo", "in_hi", "gamma", "out_lo", "out_hi"]
    p = d.params[2]
    assert (p.type, p.default, p.min, p.max, p.choices) == ("Float", 1.0, 0.1, 10.0, None)
    assert p.doc
    assert d.inputs == {"x": "GrayOrColor"} and d.outputs == {"out": "Like(x)"}
    assert d.inputs["x"] is R.GrayOrColor and d.optional_inputs == {}
    c = d.specialise({"x": "Color"})
    assert c.inputs == {"x": "Color"} and c.outputs == {"out": "Color"} and c.label == "levels[Color]"
    g = d.specialise({"x": Gray})
    assert g.inputs["x"] is Gray and g.outputs["out"] is Gray
    assert d.default_output == "out" and d.tileable and d.res_stable and d.doc
    assert (d.name, d.category, d.version) == ("levels", "tone", 1)


def test_every_registered_node_compiles_to_a_prelude():
    for d in get_registry():
        for k in d.concrete_kernels():
            src = k.source()
            assert "struct Ctx" in src and "struct Params" in src
            assert "fn lowbias32" in src and "fn wrap_coord" in src


def _decl(reg, name="t_node"):
    return reg.node(name, category="noise", outputs={"out": Gray},
                    wgsl="noise/perlin.wgsl")(lambda ctx: None)


def test_bad_declarations_are_refused():
    with pytest.raises(RegistryError, match="lower snake"):
        R.make_decl("BadName", category="noise", outputs={"out": Gray}, wgsl="x.wgsl")
    with pytest.raises(RegistryError, match="category"):
        R.make_decl("x", category="nope", outputs={"out": Gray}, wgsl="x.wgsl")
    with pytest.raises(RegistryError, match="default_output"):
        R.make_decl("x", category="noise", outputs={"out": Gray}, default_output="o", wgsl="x")
    with pytest.raises(RegistryError, match="reserved"):
        R.make_decl("x", category="noise", outputs={"out": Gray}, wgsl="x",
                    params={"has_x": Float(0, 1)})
    with pytest.raises(RegistryError, match="outside"):
        R.make_decl("x", category="noise", outputs={"out": Gray}, wgsl="x",
                    params={"a": Float(0, 1, default=2)})
    with pytest.raises(RegistryError, match="unknown field type"):
        R.make_decl("x", category="noise", outputs={"out": "Grey"}, wgsl="x")
    with pytest.raises(RegistryError, match="kernels="):
        R.make_decl("x", category="noise", outputs={"out": Gray}, passes=lambda p: None)


def test_an_unknown_check_cannot_be_skipped():
    """A misspelt name used to be accepted and skipped nothing."""
    from patina.testing import properties as P

    for bad in (("res",), ("roll", "seems"), "roll"):
        with pytest.raises(RegistryError, match="fresh_process, ranges, resolution"):
            R.TestSpec(skip=bad)
    assert R.TestSpec(skip=R.CHECKS).skip == R.CHECKS
    assert all(callable(getattr(P, f"check_{name}")) for name in R.CHECKS)


def test_duplicate_name_refused():
    reg = Registry("t")
    _decl(reg)
    with pytest.raises(RegistryError, match="twice"):
        _decl(reg)


def test_uniform_fields_follow_declaration_and_optional_flags():
    d = R.make_decl(
        "x", category="filter", inputs={"a": Gray}, optional_inputs={"mask": Gray, "tint": Color},
        outputs={"out": Color}, wgsl="x",
        params={"k": Int(0, 3), "c": ColorParam("#ffffff"), "m": Enum("a", "b", default="b"),
                "s": Seed(), "r": Length(0, 1, default=0.5)})
    assert d.uniform_fields() == [("k", "i32"), ("c", "vec4<f32>"), ("m", "u32"), ("s", "u32"),
                                  ("r", "f32"), ("has_mask", "u32"), ("has_tint", "u32")]
    ctx = R.Context(size=(256, 256))
    pv = d.pack_values(d.full_params({}), ctx, bound_optional={"tint"})
    assert pv["m"] == 1 and pv["r"] == 128.0 and pv["c"] == (1.0, 1.0, 1.0, 1.0)
    assert pv["has_mask"] == 0 and pv["has_tint"] == 1
    # group 1 order: inputs then optional inputs
    k = d.kernel()
    assert [n for n, _ in k.group1()] == ["a", "mask", "tint"]


def test_neighbourhood_adds_coverage_and_island_bindings():
    k = get_registry().lookup("blur").kernels()[0].specialise({"src": Gray})
    src = k.prelude()
    assert "var coverage: texture_2d<f32>" in src and "var island_id: texture_2d<u32>" in src


def test_full_params_fills_defaults_and_refuses_unknown():
    d = get_registry().lookup("levels")
    assert d.full_params({"gamma": 2})["gamma"] == 2.0
    with pytest.raises(RegistryError, match="unknown"):
        d.full_params({"low": 1})


def test_no_hand_written_structs_or_bindings_in_node_wgsl():
    """internals 2.3: the generator is the single source of Params/Ctx/bindings/RNG."""
    bad = re.compile(r"^\s*(struct\s+(Params|Ctx)\b|@group\s*\(|@binding\s*\(|fn\s+lowbias32\b)",
                     re.M)
    offenders = []
    for p in WGSL_DIR.rglob("*.wgsl"):
        if p.name in ("rng.wgsl", "common.wgsl"):
            continue
        if bad.search(p.read_text()):
            offenders.append(str(p))
    assert not offenders, f"hand-written struct/binding in {offenders}"


def test_wgsl_libraries_are_included_once_after_common():
    """``// #include "lib/x.wgsl"`` puts the library once, after common.wgsl, before Ctx."""
    src = get_registry().lookup("fbm").kernels()[0].source()
    lib = (WGSL_DIR / "lib/noise.wgsl").read_text()
    assert src.count(lib) == 1
    assert src.index((WGSL_DIR / "common.wgsl").read_text()) < src.index(lib) < src.index("struct Ctx")
    # a kernel that includes nothing gets no library
    assert "noise_lattice_offset" not in get_registry().lookup("invert").specialise(
        {"x": "Gray"}).kernels()[0].source()
    assert R.wgsl_includes('// #include "lib/pattern.wgsl"\n// #include "lib/pattern.wgsl"\n') == [
        "lib/pattern.wgsl"]


@pytest.mark.parametrize("line,match", [
    ('// #include "lib/nope.wgsl"', "not found"),
    ('// #include "common.wgsl"', "only files under lib/"),
    ('// #include "lib/../common.wgsl"', "only files under lib/"),
])
def test_wgsl_include_errors(line, match):
    with pytest.raises(RegistryError, match=match):
        R.wgsl_includes(line, "t")


def test_wgsl_libraries_use_no_ctx_params_or_bindings():
    """Libraries sit before the generated Ctx/Params/bindings, like common.wgsl. A struct of their own (surface.wgsl) is fine."""
    bad = re.compile(r"\b(ctx|params)\.|@group\s*\(|@binding\s*\(|^\s*struct\s+(Ctx|Params)\b", re.M)
    libs = sorted((WGSL_DIR / "lib").glob("*.wgsl"))
    assert libs
    for p in libs:
        code = "\n".join(line.split("//", 1)[0] for line in p.read_text().splitlines())
        assert not bad.search(code), p


def test_hex_colour_default_is_linear():
    c = ColorParam("#808080")
    assert abs(c.default[0] - 0.21586050) < 1e-6


def test_kernels_compile_on_device(gpu_device):
    from patina.core.wgpu_errors import WgpuLogCollector

    with WgpuLogCollector() as logs:
        for d in get_registry():
            for k in d.concrete_kernels():
                gpu_device.create_shader_module(code=k.source())
    logs.raise_if_any()


@pytest.mark.parametrize("node,params", [
    ("perlin", {"freq": 1.5}),            # was silently freq 1
    ("perlin", {"seed": -1}),             # was masked
    ("perlin", {"seed": 2**40}),
    ("perlin", {"freq": "abc"}),          # was a raw ValueError
    ("perlin", {"freq": float("nan")}),
    ("perlin", {"freq": float("inf")}),
    ("perlin", {"freq": [1]}),            # was a raw TypeError
    ("perlin", {"freq": "8"}),
    ("perlin", {"freq": True}),
    ("levels", {"gamma": "1.5"}),
    ("levels", {"gamma": [1.0]}),
    ("const_color", {"value": [1.0, 0.5, 0.25, 1.0]}),  # was truncated to three
    ("const_color", {"value": "abc"}),
])
def test_full_params_checks_before_converting(node, params):
    d = R.get_registry().lookup(node)
    with pytest.raises(R.RegistryError):
        d.full_params(params)


def test_bool_enum_and_pairs_check_raw_values():
    b = R.Bool(True)
    b.bind("flag")
    for bad in ("false", "true", 2, [1]):
        with pytest.raises(R.RegistryError):
            b.check(bad)
    e = R.Enum("a", "b", "c")
    e.bind("mode")
    for bad in (-1, 0, "d"):
        with pytest.raises(R.RegistryError):
            e.check(bad)
    v = R.Vec2Param(0, 1, (0.5, 0.5))
    v.bind("p")
    for bad in ("01", [0.5], [0.5, "x"], 0.5):
        with pytest.raises(R.RegistryError):
            v.check(bad)
    iv = R.IntVec2Param(0, 8, (1, 1))
    iv.bind("q")
    for bad in ([1.5, 1], [float("inf"), 1], "11"):
        with pytest.raises(R.RegistryError):
            iv.check(bad)


def test_get_registry_raises_again_after_a_failed_import(monkeypatch):
    import importlib

    calls = []
    real = importlib.import_module

    def failing(name, *a, **k):
        if name.startswith("patina.tex.nodes."):
            calls.append(name)
            raise ImportError("boom")
        return real(name, *a, **k)

    monkeypatch.setattr(R, "_loaded", False)
    monkeypatch.setattr(importlib, "import_module", failing)
    for _ in range(2):  # the second call must not hand out a partial registry
        with pytest.raises(ImportError):
            R.get_registry()
    assert len(calls) == 2
    monkeypatch.setattr(importlib, "import_module", real)
    assert R.get_registry().lookup("perlin") is not None
