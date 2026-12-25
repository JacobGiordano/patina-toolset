"""Layer stack: the seven height modes against numbers worked out by hand, stack reads
(below, mask_of, alpha_of), finalize (normals, height normalisation, ao, defaults), statistics and
their warnings, and the misuse errors E207 / E208.

Inputs are 4-texel patterns tiled over the 16 x 16 minimum canvas, so every expected value below is
a hand calculation of the maths in docs/internals.md, section 10.2, written out as a
literal. Nothing here is compared with patina/tex/reference/stack.py.
"""

import numpy as np
import pytest

from patina.core.evaluator import EvaluationError, Evaluator
from patina.lang.interp import compile_recipe

N = 16
TOL = 1e-5


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def tile(vals):
    """Four values -> a 16 x 16 field: texel (y, x) holds vals[x % 4]."""
    row = np.array(vals, dtype=np.float32)
    return np.tile(row, (N, N // 4))


def first4(a):
    return [float(v) for v in a[0, :4]]


def feed(nid):
    return {"id": nid, "type": "__feed__", "version": 1, "params": {}, "inputs": {}}


def one_layer_doc(height, mask=True, profile=True, opacity=1.0, extra_base=None, extra_top=None):
    """IR: feeds H (base height), m (mask), p (layer profile); base surface, one layer 'L', material."""
    nodes = [feed("fh"), feed("fm"), feed("fp")]
    base_in = {"height": "fh.out", **(extra_base or {})}
    top_in = {"height": "fp.out"} if profile else {}
    top_in.update(extra_top or {})
    nodes += [{"id": "sb", "type": "surface", "version": 1, "params": {}, "inputs": base_in},
              {"id": "st", "type": "surface", "version": 1, "params": {}, "inputs": top_in}]
    lin = {"below": "sb.out", "surface": "st.out"}
    if mask:
        lin["mask"] = "fm.out"
    nodes.append({"id": "L", "type": "layer", "version": 1,
                  "params": {"name": "L", "height": height, "opacity": opacity}, "inputs": lin})
    nodes.append({"id": "M", "type": "material", "version": 1,
                  "params": {"relief": 0.02, "wrap": True, "ao_radius": 0.05}, "inputs": {"stack": "L.stack"}})
    return {"patina_ir": 1, "kind": "material", "seed": 0, "wrap": True, "nodes": nodes,
            "outputs": {ch: f"M.{ch}" for ch in ("albedo", "roughness", "metallic", "height", "normal",
                                                 "ao", "emissive", "opacity")}, "names": {}}


def run_layer(ev, height, H, m, p, **kw):
    doc = one_layer_doc(height, **kw)
    feeds = {"fh": {"out": tile(H)}, "fm": {"out": tile(m)}, "fp": {"out": tile(p)}}
    r = ev.evaluate(doc, size=(N, N), feeds=feeds,
                    outputs=["layer:L.height", "layer:L.alpha", "layer:L.mask"])
    return (first4(r.fields["layer:L.height"]), first4(r.fields["layer:L.alpha"]),
            first4(r.fields["layer:L.mask"]))


def close(got, want):
    assert np.allclose(got, want, atol=TOL, rtol=0), (got, want)


H4 = [0.2, 0.5, 0.8, 1.0]
M4 = [0.0, 0.5, 1.0, 0.25]
P4 = [1.0, 0.4, 0.5, 2.0]


# ---------------------------------------------------------------- the seven modes, by hand

def test_add(ev):
    # H' = H + m * t * p, t = 0.5: 0.2 + 0; 0.5 + 0.5*0.5*0.4 = 0.6; 0.8 + 1*0.5*0.5 = 1.05;
    # 1.0 + 0.25*0.5*2 = 1.25.  alpha = m.
    h, a, m = run_layer(ev, {"mode": "add", "thickness": 0.5}, H4, M4, P4)
    close(h, [0.2, 0.6, 1.05, 1.25])
    close(a, [0.0, 0.5, 1.0, 0.25])
    close(m, [0.0, 0.5, 1.0, 0.25])


def test_add_without_profile_uses_one(ev):
    # p = 1: 0.2; 0.5 + 0.5*0.5 = 0.75; 0.8 + 0.5 = 1.3; 1.0 + 0.125 = 1.125
    h, _, _ = run_layer(ev, {"mode": "add", "thickness": 0.5}, H4, M4, P4, profile=False)
    close(h, [0.2, 0.75, 1.3, 1.125])


def test_subtract(ev):
    # H' = H - m * d * p, d = 0.2: 0.2; 0.5 - 0.5*0.2*0.4 = 0.46; 0.8 - 0.1 = 0.7; 1.0 - 0.25*0.2*2 = 0.9
    h, a, _ = run_layer(ev, {"mode": "subtract", "depth": 0.2}, H4, M4, P4)
    close(h, [0.2, 0.46, 0.7, 0.9])
    close(a, M4)


HM_MASK = [1.0, 1.0, 1.0, 0.5]


def test_height_max_hard(ev):
    # Hc = 0.3 + 0.5 p = [0.8, 0.5, 0.55, 1.3]; Hc - H = [0.6, 0, -0.25, 0.3]
    # step (s = 0) = [1, 0.5, 0, 1]; alpha = m * step = [1, 0.5, 0, 0.5]
    # H' = H + alpha (Hc - H) = [0.8, 0.5, 0.8, 1.15]
    h, a, _ = run_layer(ev, {"mode": "height_max", "level": 0.3, "scale": 0.5, "softness": 0.0},
                        H4, HM_MASK, P4)
    close(a, [1.0, 0.5, 0.0, 0.5])
    close(h, [0.8, 0.5, 0.8, 1.15])


def test_height_max_soft(ev):
    # s = 0.4, smoothstep(-0.4, 0.4, x) with t = (x + 0.4) / 0.8:
    #   x = 0.6 -> 1;  x = 0 -> t = 0.5 -> 0.5;  x = -0.25 -> t = 0.1875 -> 0.1875^2 * 2.625 = 0.09228515625
    #   x = 0.3 -> t = 0.875 -> 0.765625 * 1.25 = 0.95703125
    # alpha = m * that = [1, 0.5, 0.09228515625, 0.478515625]
    # H' = [0.8, 0.5, 0.8 - 0.25 * 0.09228515625 = 0.7769287109375, 1.0 + 0.3 * 0.478515625 = 1.1435546875]
    h, a, _ = run_layer(ev, {"mode": "height_max", "level": 0.3, "scale": 0.5, "softness": 0.4},
                        H4, HM_MASK, P4)
    close(a, [1.0, 0.5, 0.09228515625, 0.478515625])
    close(h, [0.8, 0.5, 0.7769287109375, 1.1435546875])


def test_height_max_fillet(ev):
    # level 0.5, scale 0, k = 0.4: Hc - H = [0.3, 0, -0.3, -0.5]; q = max(k - |d|, 0) / k = [0.25, 1, 0.25, 0]
    # added thickness = max(d, 0) + q^2 k / 4 = [0.30625, 0.1, 0.00625, 0]; it shows as smoothstep(0, k / 8 = 0.05, that):
    # [1, 1, 0.125^2 * 2.75 = 0.04296875, 0]
    h, a, _ = run_layer(ev, {"mode": "height_max", "level": 0.5, "scale": 0.0, "fillet": 0.4}, H4, [1.0] * 4, P4)
    close(h, [0.50625, 0.6, 0.80625, 1.0])
    close(a, [1.0, 1.0, 0.04296875, 0.0])
    # half a mask: half the thickness, half the coverage; softness replaces k / 8
    h, a, _ = run_layer(ev, {"mode": "height_max", "level": 0.5, "scale": 0.0, "fillet": 0.4, "softness": 0.2},
                        H4, [0.5] * 4, P4)
    close(h, [0.353125, 0.55, 0.803125, 1.0])
    close(a, [0.5, 0.25, 0.5 * (0.03125 ** 2 * (3 - 0.0625)), 0.0])


def sunk_wall():
    """Four blocks 0.7 high on a 32-texel grid of gaps at 0, one of them sunk to 0.3 (relief: faces 0.7, joints 0)."""
    h = np.full((128, 128), 0.7, np.float32)
    h[:64, :64] = 0.3
    for a in (h, h.T):
        a[:3], a[61:67], a[125:] = 0.0, 0.0, 0.0
    return h


@pytest.mark.parametrize("mode", ["height_max", "height_blend", "replace"])
def test_follow_counts_level_from_the_surface_below(ev, mode):
    """A layer with follow lies on a wall whatever the wall's own height: shifting the wall by 5 shifts it along."""
    doc = one_layer_doc({"mode": mode, "level": -0.05, "scale": 0.0, "follow": 0.04}, mask=False)
    h = sunk_wall()
    got = [ev.evaluate(doc, size=h.shape, feeds={"fh": {"out": h + s}, "fm": {"out": h}, "fp": {"out": h}},
                       outputs=["layer:L.height", "layer:L.alpha"]).fields for s in (0.0, 5.0)]
    assert np.allclose(got[0]["layer:L.height"] + 5, got[1]["layer:L.height"], atol=2e-5)
    assert np.allclose(got[0]["layer:L.alpha"], got[1]["layer:L.alpha"], atol=2e-4)


def test_follow_fills_joints_and_covers_the_sunk_piece(ev):
    h = sunk_wall()
    def cover(**k):
        doc = one_layer_doc({"mode": "height_max", "scale": 0.0, **k}, mask=False)
        return ev.evaluate(doc, size=h.shape, feeds={"fh": {"out": h}, "fm": {"out": h}, "fp": {"out": h}},
                           outputs=["layer:L.alpha"]).fields["layer:L.alpha"]
    a = cover(level=-0.03, follow=0.08)
    assert a[96, 64] == 1 and a[64, 96] == 1            # the joints between two proud pieces
    assert a[8, 32] == 1 and a[96, 96] == 0             # the sunk piece beside its joints; not a proud one
    assert cover(level=-0.5, follow=0.08)[8, 32] == 0   # lower the level and the piece comes through


def test_follow_and_fillet_stay_out_of_the_ir_when_off():
    r = compile_recipe('s = surface(height=fbm(freq=4))\nmaterial(base=s, layers=[layer("a", s, height=height_max(level=1, follow=0)), '
                     'layer("b", s, height=height_max(follow=0.03, fillet=0.1))])\n')
    a, b = (n["params"]["height"] for n in r.ir["nodes"] if n["type"] == "layer")
    assert set(a) == {"mode", "level", "scale", "softness"} and b["follow"] == 0.03 and b["fillet"] == 0.1


def test_follow_range_in_ir(ev):
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(one_layer_doc({"mode": "replace", "follow": 0.5}), size=(N, N),
                    feeds={k: {"out": tile(H4)} for k in ("fh", "fm", "fp")})
    assert e.value.diagnostics[0]["code"] == "E205"


@pytest.mark.parametrize("layer, warns", [('layer("a", s)', True), ('layer("a", s, height=keep())', False),
                                          ('layer("a", flat)', False), ('layer("a", s, height=add(thickness=0.1))', False)])
def test_ignored_layer_height_is_w236(layer, warns):
    r = compile_recipe(f's = surface(height=fbm(freq=4))\nflat = surface(roughness=0.4)\nmaterial(base=s, layers=[{layer}])\n')
    assert ("W236" in [d.code for d in r.diagnostics]) == warns


def test_height_min(ev):
    # H - Hc = [-0.6, 0, 0.25, -0.3]; step = [0, 0.5, 1, 0]; alpha = m * step = [0, 0.5, 1, 0]
    # H' = H + alpha (Hc - H) = [0.2, 0.5, 0.55, 1.0]
    h, a, _ = run_layer(ev, {"mode": "height_min", "level": 0.3, "scale": 0.5, "softness": 0.0},
                        H4, HM_MASK, P4)
    close(a, [0.0, 0.5, 1.0, 0.0])
    close(h, [0.2, 0.5, 0.55, 1.0])


HB_H = [0.5, 0.5, 0.5, 0.5]
HB_P = [0.5, 0.7, 0.2, 1.6]
HB_M = [0.5, 0.5, 0.75, 0.01]
HB = {"mode": "height_blend", "level": 0.0, "scale": 1.0, "range": 1.0, "softness": 0.1}


def test_height_blend(ev):
    # Hc = p; x = (Hc - H) + (2m - 1) r, r = 1, s = 0.1:
    #  texel 0: x = 0 + 0 = 0 -> 0.5; endpoint factors are 1 at m = 0.5 -> alpha 0.5, H' = 0.5
    #  texel 1: x = 0.2 -> 1 -> alpha 1, H' = 0.7
    #  texel 2: x = -0.3 + 0.5 = 0.2 -> 1 -> alpha 1, H' = 0.2 (the mask wins although lower)
    #  texel 3: m = 0.01: x = 1.1 - 0.98 = 0.12 -> 1; * smoothstep(0, 0.02, 0.01) = 0.5 -> 0.5;
    #           1 - (1 - 0.5) * smoothstep(0, 0.02, 0.99) = 0.5 -> alpha 0.5, H' = 0.5 + 0.5 * 1.1 = 1.05
    h, a, _ = run_layer(ev, HB, HB_H, HB_M, HB_P)
    close(a, [0.5, 1.0, 1.0, 0.5])
    close(h, [0.5, 0.7, 0.2, 1.05])


def test_height_blend_endpoints_exact(ev):
    # m = 0 -> alpha exactly 0 even where the layer is far higher; m = 1 -> exactly 1 even where lower
    h, a, _ = run_layer(ev, HB, HB_H, [0.0, 1.0, 0.0, 1.0], [5.0, -5.0, 0.6, 0.4])
    close(a, [0.0, 1.0, 0.0, 1.0])
    close(h, [0.5, -5.0, 0.5, 0.4])


def test_height_blend_opacity_scales_alpha(ev):
    # internals 10.2: opacity multiplies the coverage, the comparison uses the mask
    # alone. texel 1 above: alpha 1 * 0.5 = 0.5, H' = 0.5 + 0.5 * 0.2 = 0.6
    h, a, m = run_layer(ev, HB, HB_H, HB_M, HB_P, opacity=0.5)
    close(a, [0.25, 0.5, 0.5, 0.25])
    close(h, [0.5, 0.6, 0.35, 0.775])
    close(m, [0.25, 0.25, 0.375, 0.005])


def test_replace(ev):
    # Hc = 0.1 + 0.5 p = [0.6, 0.3, 0.35, 1.1]; H' = H + m (Hc - H):
    # 0.2; 0.5 + 0.5 * -0.2 = 0.4; 0.35; 1.0 + 0.25 * 0.1 = 1.025
    h, a, _ = run_layer(ev, {"mode": "replace", "level": 0.1, "scale": 0.5}, H4, M4, P4)
    close(h, [0.2, 0.4, 0.35, 1.025])
    close(a, M4)


def test_keep(ev):
    h, a, _ = run_layer(ev, {"mode": "keep"}, H4, M4, P4)
    close(h, H4)
    close(a, M4)


def test_opacity_and_mask_clamp(ev):
    # mask clamped to [0, 1] first: [-0.5, 1.5, 0.5, 2] -> [0, 1, 0.5, 1]; times opacity 0.5
    # add t = 1, p = 1: H' = H + m
    h, a, m = run_layer(ev, {"mode": "add", "thickness": 1.0}, H4, [-0.5, 1.5, 0.5, 2.0], P4,
                        profile=False, opacity=0.5)
    close(m, [0.0, 0.5, 0.25, 0.5])
    close(a, [0.0, 0.5, 0.25, 0.5])
    close(h, [0.2, 1.0, 1.05, 1.5])


def test_channels_follow_alpha(ev):
    # roughness 0.2 under 0.9 with alpha = m: 0.2 + m * 0.7 = [0.2, 0.55, 0.9, 0.375]
    # metallic is not set by the layer: unchanged (base default 0); albedo too (base default 0.5)
    doc = one_layer_doc({"mode": "keep"}, extra_base={"roughness": "rb.out"}, extra_top={"roughness": "rt.out"})
    doc["nodes"][:0] = [{"id": "rb", "type": "const_gray", "version": 1, "params": {"value": 0.2}, "inputs": {}},
                        {"id": "rt", "type": "const_gray", "version": 1, "params": {"value": 0.9}, "inputs": {}}]
    feeds = {"fh": {"out": tile(H4)}, "fm": {"out": tile(M4)}, "fp": {"out": tile(P4)}}
    r = ev.evaluate(doc, size=(N, N), feeds=feeds)
    close(first4(r.fields["roughness"]), [0.2, 0.55, 0.9, 0.375])
    assert np.all(r.fields["metallic"] == 0.0)
    assert np.allclose(r.fields["albedo"][..., :3], 0.5) and np.all(r.fields["albedo"][..., 3] == 1.0)
    assert r.material["layers"][0]["channels"] == ["roughness"]     # keep: height is not written


def _albedo_doc(blend):
    doc = one_layer_doc({"mode": "keep"}, extra_base={"albedo": "ab.out", "roughness": "rb.out"},
                        extra_top={"albedo": "at.out", "roughness": "rt.out"})
    doc["nodes"][:0] = [
        {"id": "ab", "type": "const_color", "version": 1, "params": {"value": [0.5, 0.4, 0.2]}, "inputs": {}},
        {"id": "at", "type": "const_color", "version": 1, "params": {"value": [0.5, 1.0, 0.0]}, "inputs": {}},
        {"id": "rb", "type": "const_gray", "version": 1, "params": {"value": 0.2}, "inputs": {}},
        {"id": "rt", "type": "const_gray", "version": 1, "params": {"value": 0.9}, "inputs": {}}]
    if blend is not None:
        next(n for n in doc["nodes"] if n["id"] == "L")["params"]["blend_albedo"] = blend
    return doc


def _albedo(ev, blend):
    feeds = {"fh": {"out": tile(H4)}, "fm": {"out": tile(M4)}, "fp": {"out": tile(P4)}}
    r = ev.evaluate(_albedo_doc(blend), size=(N, N), feeds=feeds, outputs=["albedo", "roughness"])
    a = r.fields["albedo"]
    return [[float(v) for v in a[0, :4, c]] for c in range(4)], first4(r.fields["roughness"])


@pytest.mark.parametrize("blend", [None, "normal"])
def test_blend_albedo_normal(ev, blend):
    # below (0.5, 0.4, 0.2), layer (0.5, 1, 0), alpha = m = [0, 0.5, 1, 0.25]:
    # C' = below + m * (layer - below): R 0.5; G 0.4 + 0.6 m; B 0.2 - 0.2 m
    (r, g, b, a), rough = _albedo(ev, blend)
    close(r, [0.5] * 4)
    close(g, [0.4, 0.7, 1.0, 0.55])
    close(b, [0.2, 0.1, 0.0, 0.15])
    close(a, [1.0] * 4)
    close(rough, [0.2, 0.55, 0.9, 0.375])


def test_blend_albedo_multiply(ev):
    # c = below * layer = (0.25, 0.4, 0.0); C' = below + m * (c - below):
    # R 0.5 - 0.25 m = [0.5, 0.375, 0.25, 0.4375]; G stays 0.4; B 0.2 - 0.2 m = [0.2, 0.1, 0, 0.15]
    # roughness is not albedo: still the normal blend [0.2, 0.55, 0.9, 0.375]; A stays 1
    (r, g, b, a), rough = _albedo(ev, "multiply")
    close(r, [0.5, 0.375, 0.25, 0.4375])
    close(g, [0.4] * 4)
    close(b, [0.2, 0.1, 0.0, 0.15])
    close(a, [1.0] * 4)
    close(rough, [0.2, 0.55, 0.9, 0.375])


def test_blend_albedo_multiply_with_opacity(ev):
    # opacity 0.5 halves alpha: R 0.5 - 0.125 m = [0.5, 0.4375, 0.375, 0.46875]
    doc = _albedo_doc("multiply")
    next(n for n in doc["nodes"] if n["id"] == "L")["params"]["opacity"] = 0.5
    feeds = {"fh": {"out": tile(H4)}, "fm": {"out": tile(M4)}, "fp": {"out": tile(P4)}}
    r = ev.evaluate(doc, size=(N, N), feeds=feeds, outputs=["albedo"])
    close([float(v) for v in r.fields["albedo"][0, :4, 0]], [0.5, 0.4375, 0.375, 0.46875])


def test_blend_albedo_bad_value_in_ir(ev):
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(_albedo_doc("screen"), size=(N, N),
                    feeds={k: {"out": tile(H4)} for k in ("fh", "fm", "fp")})
    d = e.value.diagnostics[0]
    assert d["code"] == "E205" and d["node"] == "L" and "blend_albedo" in d["message"]


def test_blend_albedo_in_recipes():
    text = ("base = surface(albedo='#808080')\nstain = surface(albedo='#806040')\n"
            "material(base=base, layers=[layer('stain', stain, mask=perlin(), blend_albedo={b})])\n")
    res = compile_recipe(text.format(b='"multiply"'), "t.pat")
    assert res.ok, [str(d) for d in res.diagnostics]
    lay = next(n for n in res.ir["nodes"] if n["type"] == "layer")
    assert lay["params"]["blend_albedo"] == "multiply"
    res = compile_recipe(text.format(b='"normal"'), "t.pat")
    lay = next(n for n in res.ir["nodes"] if n["type"] == "layer")
    assert "blend_albedo" not in lay["params"]      # the default stays out of the IR
    res = compile_recipe(text.format(b='"multipy"'), "t.pat")
    assert not res.ok
    d = res.diagnostics[0]
    assert d.code == "E205" and d.span is not None and "multiply" in (d.hint or "")
    res = compile_recipe(text.format(b="1"), "t.pat")
    assert not res.ok and res.diagnostics[0].code == "E204"


# ---------------------------------------------------------------- stack reads in later layers

def _two_layer_recipe(mask2):
    return f"""
base = surface(albedo="#808080", height=gradient())
a = surface(roughness=0.9)
b = surface(metallic=1.0)
material(base=base, layers=[
    layer("one", a, mask=gradient(freq=(0, 1)), height=add(thickness=0.5)),
    layer("two", b, mask={mask2}),
])
"""


def _run_recipe(ev, text, outputs, size=N):
    res = compile_recipe(text, "t.pat")
    assert res.ok, [str(d) for d in res.diagnostics]
    return ev.evaluate(res.ir, size=(size, size), outputs=outputs)


def test_below_height_mask_of_alpha_of(ev):
    outs = ["layer:one.height", "layer:one.mask", "layer:one.alpha", "layer:two.mask"]
    r = _run_recipe(ev, _two_layer_recipe("below.height"), outs)
    want = np.clip(r.fields["layer:one.height"], 0, 1)
    assert np.abs(r.fields["layer:two.mask"] - want).max() <= TOL
    r = _run_recipe(ev, _two_layer_recipe('1 - mask_of("one")'), outs)
    assert np.abs(r.fields["layer:two.mask"] - (1 - r.fields["layer:one.mask"])).max() <= TOL
    r = _run_recipe(ev, _two_layer_recipe('alpha_of("one")'), outs)
    assert np.abs(r.fields["layer:two.mask"] - r.fields["layer:one.alpha"]).max() <= TOL


def test_below_height_by_hand(ev):
    # base H = [0.2, 0.5, 0.8, 1.0], layer 'one' adds 0.5 * m (m = [0, 0.5, 1, 0.25]):
    # below.height for layer 'two' = [0.2, 0.75, 1.3, 1.125]; its mask = clamp -> [0.2, 0.75, 1, 1]
    nodes = [feed("fh"), feed("fm"),
             {"id": "sb", "type": "surface", "version": 1, "params": {}, "inputs": {"height": "fh.out"}},
             {"id": "s1", "type": "surface", "version": 1, "params": {}, "inputs": {}},
             {"id": "L1", "type": "layer", "version": 1,
              "params": {"name": "one", "height": {"mode": "add", "thickness": 0.5}, "opacity": 1.0},
              "inputs": {"below": "sb.out", "surface": "s1.out", "mask": "fm.out"}},
             {"id": "B", "type": "below", "version": 1, "params": {"channel": "height"},
              "inputs": {"stack": "L1.stack"}},
             {"id": "L2", "type": "layer", "version": 1,
              "params": {"name": "two", "height": {"mode": "keep"}, "opacity": 1.0},
              "inputs": {"below": "L1.stack", "surface": "s1.out", "mask": "B.out"}},
             {"id": "M", "type": "material", "version": 1, "params": {}, "inputs": {"stack": "L2.stack"}}]
    doc = {"patina_ir": 1, "kind": "material", "seed": 0, "wrap": True, "nodes": nodes,
           "outputs": {"height": "M.height"}, "names": {}}
    r = ev.evaluate(doc, size=(N, N), feeds={"fh": {"out": tile(H4)}, "fm": {"out": tile(M4)}},
                    outputs=["B.out", "L2.mask", "L1.alpha", "layer:two.alpha"])
    close(first4(r.fields["B.out"]), [0.2, 0.75, 1.3, 1.125])
    close(first4(r.fields["L2.mask"]), [0.2, 0.75, 1.0, 1.0])
    close(first4(r.fields["L1.alpha"]), M4)
    close(first4(r.fields["layer:two.alpha"]), [0.2, 0.75, 1.0, 1.0])


# ---------------------------------------------------------------- misuse errors

@pytest.mark.parametrize("text, code, words", [
    ("x = below.height.levels(0, 1)\nm = surface(albedo='#808080')\nmaterial(base=m)\n", "E207", "outside a layer"),
    ("s = surface(albedo='#808080')\nmaterial(base=s, layers=[layer('a', s, mask=mask_of('b')), "
     "layer('b', s)])\n", "E208", "later layer"),
    ("s = surface(albedo='#808080')\nmaterial(base=s, layers=[layer('a', s, mask=alpha_of('a'))])\n",
     "E208", "its own"),
    ("s = surface(albedo='#808080')\nmaterial(base=s, layers=[layer('a', s), layer('b', s, mask=mask_of('c'))])\n",
     "E208", "names no layer"),
    ("s = surface(albedo='#808080')\nm = 1 - mask_of('a')\nmaterial(base=s, layers=[layer('a', s)])\nq = m.levels(0, 1)\n",
     "E208", "outside a layer"),
])
def test_stack_misuse_errors(text, code, words):
    res = compile_recipe(text, "t.pat")
    assert not res.ok
    hits = [d for d in res.diagnostics if d.code == code]
    assert hits and any(words in d.message for d in hits), [str(d) for d in res.diagnostics]


@pytest.mark.parametrize("name", ["rust.v2", "a:b", "x.y:z"])
def test_layer_name_with_dot_or_colon_is_a_compile_error(name):
    text = f's = surface(albedo="#808080")\nmaterial(base=s, layers=[layer("{name}", s)])\n'
    res = compile_recipe(text, "t.pat")
    assert not res.ok
    d = res.diagnostics[0]
    assert d.code == "E204" and d.span is not None and name in d.message
    assert d.span[1] == text.splitlines()[1].index(f'"{name}"') + 1


@pytest.mark.parametrize("name", ["", "  "])
def test_empty_layer_name_is_a_compile_error(name):
    text = f's = surface(albedo="#808080")\nmaterial(base=s, layers=[layer("{name}", s)])\n'
    res = compile_recipe(text, "t.pat")
    assert not res.ok
    d = res.diagnostics[0]
    assert d.code == "E204" and d.span is not None and "empty" in d.message


def test_dotted_layer_name_in_ir_resolves(ev):
    # IR documents can still carry a dotted name: layer:<name>.<part> splits on the last dot
    doc = one_layer_doc({"mode": "keep"})
    next(n for n in doc["nodes"] if n["id"] == "L")["params"]["name"] = "rust.v2"
    feeds = {"fh": {"out": tile(H4)}, "fm": {"out": tile(M4)}, "fp": {"out": tile(P4)}}
    r = ev.evaluate(doc, size=(N, N), feeds=feeds, outputs=["layer:rust.v2.mask"])
    close(first4(r.fields["layer:rust.v2.mask"]), M4)


def test_duplicate_layer_names_in_ir(ev):
    doc = one_layer_doc({"mode": "keep"})
    second = dict(doc["nodes"][-2], id="L2", inputs={"below": "L.stack", "surface": "st.out"})
    doc["nodes"].insert(-1, second)
    doc["nodes"][-1]["inputs"]["stack"] = "L2.stack"
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(doc, size=(N, N), feeds={k: {"out": tile(H4)} for k in ("fh", "fm", "fp")})
    assert e.value.diagnostics[0]["code"] == "E208"


def test_bad_height_mode_in_ir(ev):
    doc = one_layer_doc({"mode": "lift"})
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(doc, size=(N, N), feeds={k: {"out": tile(H4)} for k in ("fh", "fm", "fp")})
    d = e.value.diagnostics[0]
    assert d["code"] == "E216" and d["node"] == "L"


def test_synthetic_node_errors_name_the_layer(ev):
    doc = one_layer_doc({"mode": "add", "thickness": 1000.0})   # over stack_height's range
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(doc, size=(N, N), feeds={k: {"out": tile(H4)} for k in ("fh", "fm", "fp")})
    d = e.value.diagnostics[0]
    assert d["code"] == "E205" and d["node"] == "L" and d["data"]["part"] == "h"


# ---------------------------------------------------------------- finalize

def dome(n, r=0.25):
    u = (np.arange(n) + 0.5) / n
    U, V = np.meshgrid(u, u, indexing="xy")
    d2 = (U - 0.5) ** 2 + (V - 0.5) ** 2
    return np.sqrt(np.maximum(r * r - d2, 0.0)).astype(np.float32) / r


def _base_only(ev, h, n, outputs=None, relief=0.1, ao_radius=None):
    mp = {"relief": relief} if ao_radius is None else {"relief": relief, "ao_radius": ao_radius}
    nodes = [feed("fh"), {"id": "sb", "type": "surface", "version": 1, "params": {},
                          "inputs": {"height": "fh.out"}},
             {"id": "M", "type": "material", "version": 1, "params": mp,
              "inputs": {"stack": "sb.out"}}]
    doc = {"patina_ir": 1, "kind": "material", "seed": 0, "wrap": True, "nodes": nodes,
           "outputs": {ch: f"M.{ch}" for ch in ("albedo", "roughness", "metallic", "height", "normal",
                                                "ao", "emissive", "opacity")}, "names": {}}
    return ev.evaluate(doc, size=(n, n), feeds={"fh": {"out": h}}, outputs=outputs)


def test_dome_normals_directx(ev):
    # Row 0 is the top of the image. DirectX tangent space: +Y points down the image, so the
    # top side of a raised dome (it faces up the image) has y < 0, the bottom side y > 0;
    # the right side faces +X.
    n = 128
    r = _base_only(ev, dome(n), n)
    nrm = r.fields["normal"]
    assert nrm.shape == (n, n, 4) and np.all(nrm[..., 3] == 0.0)
    c = n // 2
    top, bottom, right, left = nrm[c - 20, c], nrm[c + 20, c], nrm[c, c + 20], nrm[c, c - 20]
    assert top[1] < -0.2 and bottom[1] > 0.2
    assert right[0] > 0.2 and left[0] < -0.2
    assert abs(top[0]) < 0.02 and abs(right[1]) < 0.02
    assert np.allclose(nrm[2, 2, :3], [0, 0, 1], atol=1e-6)        # flat corner
    assert np.all(nrm[..., 2] > 0)
    assert np.abs(np.linalg.norm(nrm[..., :3], axis=-1) - 1).max() < 1e-5
    assert r.material["normal"] == {"space": "tangent", "convention": "dx", "encoding": "xyz"}


def test_dome_normal_matches_normal_from_height_dx(ev):
    # the material's normal is the existing node (convention dx), decoded: n = 2 * rgb - 1
    from patina.core.registry import get_registry
    from patina.testing import properties as P

    n = 64
    h = dome(n)
    d = get_registry().lookup("normal_from_height")
    enc = P.run_node(ev, d, d.full_params({"relief": 0.1, "convention": "dx"}), {"height": h}, (n, n))["out"]
    nrm = _base_only(ev, h, n).fields["normal"]
    assert np.abs(nrm[..., :3] - (enc[..., :3] * 2 - 1)).max() < 1e-5


def test_height_normalised_and_range(ev):
    h = tile([-0.5, 0.0, 0.25, 1.5])
    r = _base_only(ev, h, N)
    close(first4(r.fields["height"]), [0.0, 0.25, 0.375, 1.0])
    assert r.material["height_range"] == [-0.5, 1.5]
    assert r.material["depth"] == pytest.approx(2.0 * 0.1)


def test_ao_is_the_ao_node(ev):
    from patina.core.registry import get_registry
    from patina.testing import properties as P

    n = 64
    h = dome(n)
    d = get_registry().lookup("ao")
    want = P.run_node(ev, d, d.full_params({"relief": 0.1, "radius": 0.05}), {"height": h}, (n, n))["out"]
    got = _base_only(ev, h, n).fields["ao"]
    assert np.array_equal(got, want)


def test_defaults_for_unset_channels(ev):
    res = compile_recipe('material(base=surface(albedo="#ff0000"))\n', "t.pat")
    assert res.ok
    r = ev.evaluate(res.ir, size=(N, N))
    f = r.fields
    assert set(f) == {"albedo", "roughness", "metallic", "height", "normal", "ao", "emissive", "opacity"}
    assert np.allclose(f["albedo"][..., :3], [1, 0, 0])
    assert np.all(f["roughness"] == 0.5) and np.all(f["metallic"] == 0.0)
    assert np.all(f["height"] == 0.0) and np.all(f["ao"] == 1.0) and np.all(f["opacity"] == 1.0)
    assert np.all(f["emissive"][..., :3] == 0.0)
    assert np.allclose(f["normal"][..., :3], [0, 0, 1])
    assert r.material["height_range"] == [0.0, 0.0] and r.material["layers"] == []
    assert not [w for w in r.warnings if w["code"] == "W230"]      # nothing set a height


def test_wrap_false_stays_e302(ev):
    res = compile_recipe('material(base=surface(albedo="#808080"), wrap=False)\n', "t.pat")
    assert res.ok
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(res.ir, size=(N, N))
    assert e.value.diagnostics[0]["code"] == "E302"


# ---------------------------------------------------------------- statistics and warnings

def _codes(r):
    return [(w["code"], w.get("data", {}).get("layer")) for w in r.warnings]


def test_coverage_stats_and_hidden_layer(ev):
    text = """
base = surface(albedo="#808080", height=gradient())
red = surface(albedo="#ff0000")
blue = surface(albedo="#0000ff", roughness=0.2)
material(base=base, layers=[
    layer("red", red, mask=gradient(freq=(0, 1)).threshold(0.5)),
    layer("blue", blue),
    layer("none", red, mask=0.0),
])
"""
    r = _run_recipe(ev, text, None, size=64)
    L = {l["name"]: l for l in r.material["layers"]}
    assert L["red"]["coverage"] == pytest.approx(50.0, abs=0.01)
    assert L["red"]["visible"] == pytest.approx(0.0, abs=0.01)     # blue covers albedo everywhere
    assert L["blue"]["coverage"] == pytest.approx(100.0, abs=0.01)
    assert L["blue"]["visible"] == pytest.approx(100.0, abs=0.01)  # 'none' covers nothing
    assert L["none"]["coverage"] == 0.0
    codes = _codes(r)
    assert ("W212", "red") in codes and ("W210", "none") in codes
    assert ("W212", "blue") not in codes and ("W210", "blue") not in codes


def test_add_does_not_hide_height(ev):
    text = """
base = surface(albedo="#808080")
bump = surface(height=gradient())
material(base=base, layers=[
    layer("bump", bump, height=add(thickness=1.0)),
    layer("paint", surface(albedo="#ff0000"), height=add(thickness=0.1)),
])
"""
    r = _run_recipe(ev, text, None)
    L = {l["name"]: l for l in r.material["layers"]}
    assert L["bump"]["visible"] == pytest.approx(100.0, abs=0.01)
    assert not [w for w in r.warnings if w["code"] == "W212"]


def test_flat_height_warns(ev):
    text = 'material(base=surface(albedo="#808080", height=0.4))\n'
    r = _run_recipe(ev, text, None)
    assert [w["code"] for w in r.warnings] == ["W230"]


def test_stats_only_with_material_channels(ev):
    r = _run_recipe(ev, _two_layer_recipe("below.height"), ["layer:one.alpha"])
    assert r.material is None and not r.warnings
    assert set(r.fields) == {"layer:one.alpha"}
    # The last layer's metallic is the material's metallic field, but asking for it
    # by its layer name is not a material channel request
    r = _run_recipe(ev, _two_layer_recipe("below.height"), ["layer:two.metallic"])
    assert r.material is None and not r.warnings
    r = _run_recipe(ev, _two_layer_recipe("below.height"), ["metallic"])
    assert r.material is not None and [L["name"] for L in r.material["layers"]] == ["one", "two"]


def test_layer_and_base_output_names(ev):
    r = _run_recipe(ev, _two_layer_recipe("below.height"),
                    ["layer:one.roughness", "layer:two.metallic", "base.height", "layer:one.normal",
                     "layer:one.ao", "layer:one.curvature", "base.albedo", "layer:two.alpha"])
    # metallic 0 (default) under metallic 1: the stack after 'two' is exactly two's alpha
    assert np.abs(r.fields["layer:two.metallic"] - r.fields["layer:two.alpha"]).max() <= TOL
    assert np.allclose(r.fields["base.albedo"][..., :3], 0.2158605, atol=1e-6)   # "#808080" linear
    assert r.fields["layer:one.normal"].shape == (N, N, 4)
    with pytest.raises(EvaluationError) as e:
        _run_recipe(ev, _two_layer_recipe("below.height"), ["layer:three.alpha"])
    assert e.value.diagnostics[0]["code"] == "E201" and "one, two" in e.value.diagnostics[0]["hint"]


# ---------------------------------------------------------------- the preset, end to end

def test_painted_metal_preset_renders_all_channels(tmp_path, capsys):
    from pathlib import Path

    from patina.cli import main

    pat = Path(__file__).resolve().parent.parent / "tests" / "data" / "painted_metal.pat"
    assert main(["check", str(pat)]) == 0
    assert "warning" not in capsys.readouterr().out.lower()
    assert main(["render", str(pat), "--all", "--size", "128", "-o", str(tmp_path), "--device", "cpu"]) == 0
    out = capsys.readouterr().out
    for ch in ("albedo", "roughness", "metallic", "height", "normal", "ao", "emissive", "opacity"):
        assert (tmp_path / f"painted_metal.{ch}.png").is_file(), ch
    for name in ("primer", "paint", "rust", "streaks", "dirt"):
        assert f"layer {name}" in out
    assert "height range" in out and "DirectX" in out
    assert main(["render", str(pat), "--output", "layer:rust.alpha", "--size", "64",
                 "-o", str(tmp_path / "rust.png"), "--device", "cpu"]) == 0
    assert (tmp_path / "rust.png").is_file()


def test_types_are_keyed_by_requested_names(ev):
    doc = one_layer_doc({"mode": "add", "thickness": 1.0})
    feeds = {"fh": {"out": tile(H4)}, "fm": {"out": tile(M4)}, "fp": {"out": tile(P4)}}
    want = ["albedo", "normal", "height", "layer:L.alpha", "base.albedo", "M.roughness"]
    r = ev.evaluate(doc, size=(N, N), feeds=feeds, outputs=want)
    assert r.types == {"albedo": "Color", "normal": "Vec3", "height": "Gray", "layer:L.alpha": "Gray",
                       "base.albedo": "Color", "M.roughness": "Gray"}
    assert set(r.types) == set(r.fields)


@pytest.mark.parametrize("where, ch, value", [
    ("base", "roughness", ("const_color", [0.5, 0.5, 0.5])),
    ("top", "roughness", ("const_color", [0.5, 0.5, 0.5])),
    ("top", "albedo", ("const_gray", 0.5)),
])
def test_surface_channel_types_checked_in_ir(ev, where, ch, value):
    typ, v = value
    key = "extra_base" if where == "base" else "extra_top"
    doc = one_layer_doc({"mode": "keep"}, **{key: {ch: "c.out"}})
    doc["nodes"][:0] = [{"id": "c", "type": typ, "version": 1, "params": {"value": v}, "inputs": {}}]
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(doc, size=(N, N), feeds={k: {"out": tile(H4)} for k in ("fh", "fm", "fp")},
                    outputs=[ch])
    d = e.value.diagnostics[0]
    assert d["code"] == "E204" and d["node"] == ("sb" if where == "base" else "st"), d
    assert ch in d["message"]


def test_hard_step_tie_band_is_device_stable(ev):
    """With softness 0 an intended tie (Hc == H) gives alpha 0.5 even when Hc is
    rounded differently (a driver fusing level + scale * p into one FMA moves it by an ulp)."""
    from patina.tex.reference.stack import height_mode

    rng = np.random.default_rng(3)
    p = rng.random(65536, dtype=np.float32)
    H = (p * np.float32(0.3)).astype(np.float32) + np.float32(0.1)            # two rounded nodes
    fused = (0.1 + 0.3 * p.astype(np.float64)).astype(np.float32)               # one FMA rounding
    assert (fused != H).mean() > 0.05      # the hazard is real: many texels differ by an ulp
    for hc_like in (H, fused):
        # height_max with level 0, scale 1 and profile hc_like: Hc = hc_like, compared with H
        _, a, _ = height_mode("height_max", H, np.float32(1.0), hc_like, level=0.0, scale=1.0)
        assert np.all(a == 0.5)
        _, a, _ = height_mode("height_min", H, np.float32(1.0), hc_like, level=0.0, scale=1.0)
        assert np.all(a == 0.5)
    # outside the band the step is hard: 1e-4 above / below
    _, a, _ = height_mode("height_max", np.float32(0.5), np.float32(1.0), np.float32(0.5001))
    assert a == 1.0
    _, a, _ = height_mode("height_max", np.float32(0.5), np.float32(1.0), np.float32(0.4999))
    assert a == 0.0
    # on the device: the review's recipe shape, base p * 0.3 + 0.1 under height_max(0.1, 0.3) on p
    text = ("p = perlin(freq=8)\nbase = surface(height=p * 0.3 + 0.1)\n"
            "top = surface(height=p, roughness=0.9)\n"
            "material(base=base, layers=[layer('t', top, height=height_max(level=0.1, scale=0.3))])\n")
    r = _run_recipe(ev, text, ["layer:t.alpha"], size=64)
    assert np.all(r.fields["layer:t.alpha"] == 0.5)


def test_material_finalize_errors_name_the_material(ev):
    """The material's normal / ao nodes report under the material's id."""
    doc = one_layer_doc({"mode": "add", "thickness": 1.0})
    next(n for n in doc["nodes"] if n["id"] == "M")["params"]["ao_radius"] = 10.0
    feeds = {k: {"out": tile(H4)} for k in ("fh", "fm", "fp")}
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(doc, size=(N, N), feeds=feeds, outputs=["M.ao"])
    d = e.value.diagnostics[0]
    assert d["code"] == "E205" and d["node"] == "M", d


@pytest.mark.parametrize("params, code", [
    ({"relief": 0.9}, "E205"), ({"relief": -0.1}, "E205"), ({"ao_radius": 0.001}, "E205"),
    ({"ao_radius": 10.0}, "E205"), ({"relief": float("nan")}, "E205"), ({"wrap": False}, "E302"),
])
def test_ir_material_params_are_checked(ev, params, code):
    """Relief, ao_radius and wrap are checked even when only albedo is requested."""
    from patina.core.stack import MATERIAL_RANGES
    from patina.lang.sig import PENDING

    for k, (lo, hi) in MATERIAL_RANGES.items():      # one source of truth with the compiler
        p = PENDING["material"].param(k)
        assert (p.lo, p.hi) == (lo, hi)
    doc = one_layer_doc({"mode": "keep"})
    next(n for n in doc["nodes"] if n["id"] == "M")["params"].update(params)
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(doc, size=(N, N), feeds={k: {"out": tile(H4)} for k in ("fh", "fm", "fp")},
                    outputs=["albedo"])
    d = e.value.diagnostics[0]
    assert d["code"] == code and d["node"] == "M", d


def test_layers_off_the_material_chain_get_no_statistics(ev):
    """An IR layer whose stack the material never uses is not in material.layers
    and hides nothing; it can still be asked for by name."""
    doc = one_layer_doc({"mode": "keep"}, extra_top={"roughness": "rt.out"})
    doc["nodes"][:0] = [{"id": "rt", "type": "const_gray", "version": 1, "params": {"value": 0.9}, "inputs": {}}]
    orphan = {"id": "O", "type": "layer", "version": 1,
              "params": {"name": "orphan", "height": {"mode": "keep"}, "opacity": 1.0},
              "inputs": {"below": "L.stack", "surface": "st.out"}}
    doc["nodes"].insert(-1, orphan)            # after L, before the material, which reads L.stack
    feeds = {"fh": {"out": tile(H4)}, "fm": {"out": tile(M4)}, "fp": {"out": tile(P4)}}
    r = ev.evaluate(doc, size=(N, N), feeds=feeds, outputs=["roughness", "layer:orphan.alpha"])
    assert [L["name"] for L in r.material["layers"]] == ["L"]
    L = r.material["layers"][0]
    assert L["index"] == 0 and L["visible"] == pytest.approx(L["coverage"])   # the orphan hides nothing
    assert np.all(r.fields["layer:orphan.alpha"] == 1.0)


@pytest.mark.parametrize("mode", ["add(thickness=150)", "subtract(depth=101)", "height_max(level=-150)",
                                  "height_blend(range=1000)", "replace(scale=200)",
                                  "height_min(softness=-1)"])
def test_height_mode_bounds_at_compile_time(mode):
    """The stack_height bounds are checked by the compiler, with a span."""
    text = f's = surface(albedo="#808080")\nmaterial(base=s, layers=[layer("a", s, height={mode})])\n'
    res = compile_recipe(text, "t.pat")
    assert res.ok
    d = [d for d in res.diagnostics if d.code == "W205"][0]
    assert d.span is not None and d.span[0] == 2 and d.message.endswith("is used"), str(d)
    assert "stack_height" not in d.message and "amount" not in d.message


def test_ao_follows_ao_radius(ev):
    """ao_radius reaches the ao node (a dropped parameter would leave the default)."""
    from patina.core.registry import get_registry
    from patina.testing import properties as P

    n = 64
    h = dome(n)
    d = get_registry().lookup("ao")
    small = _base_only(ev, h, n, outputs=["ao"], ao_radius=0.01).fields["ao"]
    large = _base_only(ev, h, n, outputs=["ao"], ao_radius=0.2).fields["ao"]
    assert np.abs(small - large).mean() > 1e-3
    for r, got in ((0.01, small), (0.2, large)):
        want = P.run_node(ev, d, d.full_params({"relief": 0.1, "radius": r}), {"height": h}, (n, n))["out"]
        assert np.array_equal(got, want)


def test_visible_with_partial_overlap(ev):
    """Two half masks at 90 degrees. 'one' (left half) and 'two' (top half) both
    write roughness, so 'one' stays visible where 'two' is off: 50 % * (1 - 50 %) = 25 %."""
    n = 64
    left = np.zeros((n, n), np.float32)
    left[:, : n // 2] = 1.0
    top = np.zeros((n, n), np.float32)
    top[: n // 2, :] = 1.0
    nodes = [feed("fa"), feed("fb"),
             {"id": "r1", "type": "const_gray", "version": 1, "params": {"value": 0.9}, "inputs": {}},
             {"id": "r2", "type": "const_gray", "version": 1, "params": {"value": 0.1}, "inputs": {}},
             {"id": "sb", "type": "surface", "version": 1, "params": {}, "inputs": {}},
             {"id": "s1", "type": "surface", "version": 1, "params": {}, "inputs": {"roughness": "r1.out"}},
             {"id": "s2", "type": "surface", "version": 1, "params": {}, "inputs": {"roughness": "r2.out"}},
             {"id": "L1", "type": "layer", "version": 1,
              "params": {"name": "one", "height": {"mode": "keep"}, "opacity": 1.0},
              "inputs": {"below": "sb.out", "surface": "s1.out", "mask": "fa.out"}},
             {"id": "L2", "type": "layer", "version": 1,
              "params": {"name": "two", "height": {"mode": "keep"}, "opacity": 1.0},
              "inputs": {"below": "L1.stack", "surface": "s2.out", "mask": "fb.out"}},
             {"id": "M", "type": "material", "version": 1, "params": {}, "inputs": {"stack": "L2.stack"}}]
    doc = {"patina_ir": 1, "kind": "material", "seed": 0, "wrap": True, "nodes": nodes,
           "outputs": {"roughness": "M.roughness"}, "names": {}}
    r = ev.evaluate(doc, size=(n, n), feeds={"fa": {"out": left}, "fb": {"out": top}})
    L = {l["name"]: l for l in r.material["layers"]}
    assert L["one"]["coverage"] == pytest.approx(50.0, abs=1e-3)
    assert L["one"]["visible"] == pytest.approx(25.0, abs=1e-3)
    assert L["two"]["coverage"] == pytest.approx(50.0, abs=1e-3)
    assert L["two"]["visible"] == pytest.approx(50.0, abs=1e-3)


@pytest.mark.parametrize("mutate, words", [
    (lambda d: d["nodes"][3].pop("id"), "no 'id'"),
    (lambda d: d["nodes"][3].pop("type"), "no 'type'"),
    (lambda d: d["nodes"].append("x"), "not an object"),
    (lambda d: d["nodes"][3].update(inputs=["a"]), "'inputs' is not an object"),
])
def test_malformed_ir_records_are_e216(ev, mutate, words):
    """A clear E216 instead of a KeyError traceback."""
    doc = one_layer_doc({"mode": "keep"})
    mutate(doc)
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(doc, size=(N, N), feeds={k: {"out": tile(H4)} for k in ("fh", "fm", "fp")})
    d = e.value.diagnostics[0]
    assert d["code"] == "E216" and words in d["message"], d


# ---- covers, ragged, and maps in the height modes

GROUND = 's = surface(height=fbm(freq=5, octaves=3), roughness=0.9)\nsoil = surface(height=0.2 * fbm(freq=20, seed=4), roughness=0.9)\n'


def _blend(ev, mode, *names, pre=GROUND, n=256):
    r = compile_recipe(f'{pre}material(base=s, layers=[layer("soil", soil, height={mode})])\n', "t.pat")
    assert r.ok, r.diagnostics
    return ev.evaluate(r.ir, size=(n, n), outputs=[f"layer:soil.{x}" for x in names]).fields


@pytest.mark.parametrize("mode", ["height_max", "height_min", "height_blend"])
@pytest.mark.parametrize("share", [0.1, 0.3, 0.8])
def test_covers_finds_the_level(ev, mode, share):
    extra = ", softness=0" if mode == "height_blend" else ""
    mask = ', mask=0.5' if mode == "height_blend" else ""
    r = compile_recipe(f'{GROUND}material(base=s, layers=[layer("soil", soil{mask}, height={mode}(covers={share}{extra}))])\n', "t.pat")
    for n in (128, 512):
        a = ev.evaluate(r.ir, size=(n, n), outputs=["layer:soil.alpha"]).fields["layer:soil.alpha"]
        assert abs(float(a.mean()) - share) < 0.02, (n, float(a.mean()))


def test_covers_with_no_ragged_edge_is_a_flat_water_table(ev):
    f = _blend(ev, "height_max(covers=0.4, scale=0, ragged=0)", "alpha", "height")
    wet = f["layer:soil.height"][f["layer:soil.alpha"] == 1]
    assert wet.size > 10000 and np.ptp(wet) < 1e-5


def test_ragged_breaks_the_border_up(ev):
    def border(**k):
        a = _blend(ev, "height_max(" + ", ".join(f"{x}={y}" for x, y in k.items()) + ")", "alpha", pre=GROUND.replace("fbm(freq=5, octaves=3)", "perlin(freq=3)"))["layer:soil.alpha"]
        return float(np.abs(np.diff(a, axis=0)).sum() + np.abs(np.diff(a, axis=1)).sum())
    assert border(covers=0.4, scale=0, ragged=0.6) > 1.5 * border(covers=0.4, scale=0, ragged=0)


def test_level_scale_and_thickness_take_a_map(ev):
    left = 'left = gradient(phase=0.25) < 0.5\n'            # 1 in the middle half, columns 64 to 192
    a = _blend(ev, "height_max(level=left * 5 - 2.5)", "alpha", pre=GROUND + left)["layer:soil.alpha"]
    assert a[:, 72:184].min() == 1 and a[:, :56].max() == 0
    f = _blend(ev, "add(thickness=left)", "height", pre=GROUND + left)["layer:soil.height"]
    g = _blend(ev, "keep()", "height", pre=GROUND + left)["layer:soil.height"]
    assert np.abs(f - g)[:, :56].max() < 1e-6 < np.abs(f - g)[:, 72:184].max()
    more = _blend(ev, "height_max(covers=0.3, level=left)", "alpha", pre=GROUND + left)["layer:soil.alpha"]
    assert abs(float(more.mean()) - 0.3) < 0.02 and more[:, 72:184].mean() > 0.5 > 0.05 > more[:, :56].mean()   # the map says where, covers how much


def test_covers_zero_hides_nothing(ev):
    assert _blend(ev, "height_max(covers=0)", "alpha")["layer:soil.alpha"].mean() < 1e-3
    off = compile_recipe(GROUND + 'material(base=s, layers=[layer("a", soil, height=height_max(covers=0))])\n')
    assert off.ok and not ev.evaluate(off.ir, size=(64, 64), outputs=["height"]).warnings        # a knob at zero is no mistake


def test_covers_and_ragged_stay_out_of_the_ir_when_off():
    r = compile_recipe(GROUND + 'material(base=s, layers=[layer("a", soil, height=height_max(level=1)), layer("b", soil, height=height_max(covers=0.2))])\n')
    a, b = (n["params"]["height"] for n in r.ir["nodes"] if n["type"] == "layer")
    assert set(a) == {"mode", "level", "scale", "softness"} and b["covers"] == 0.2 and b["ragged"] == 0.3


def test_a_mask_times_zero_is_a_layer_turned_off(ev):
    t = 'knob = {}\nm = fbm(freq=4) * min(1, 2 * knob) * (1 - fbm(freq=2))\nmaterial(base=surface(albedo="#888888", height=fbm(freq=3)), layers=[layer("a", surface(albedo="#111111"), mask=m)])\n'
    codes = lambda k: [w["code"] for w in ev.evaluate(compile_recipe(t.format(k)).ir, size=(64, 64)).warnings]
    assert "W210" not in codes("0.0") and "W210" in codes("1e-6")


def test_material_takes_the_maps_of_its_base_directly():
    maps = 'albedo="#887766", roughness=0.8, height=h'
    a, b = (compile_recipe(f"h = fbm(freq=4)\nmaterial({x}, relief=0.02)\n") for x in (maps, f"base=surface({maps})"))
    assert a.ok and b.ok and [(n["type"], n["inputs"], n["params"]) for n in a.ir["nodes"]] == [(n["type"], n["inputs"], n["params"]) for n in b.ir["nodes"]]
