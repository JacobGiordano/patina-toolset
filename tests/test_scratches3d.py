"""scratches3d on synthetic position / normal maps (atlas mode, no mesh, no Blender): GPU vs the
numpy reference on a real surface, layout independence and no step at a UV cut, direction, density,
width in metres, resolution stability, seeds, the per-cell limit (E205) and no W310 in assets."""

from __future__ import annotations

import math

import numpy as np
import pytest

from patina.core.diagnostics import format_text
from patina.core.evaluator import EvaluationError, get_evaluator
from patina.core.registry import Context, get_registry
from patina.lang.asset import compile_asset
from patina.tex.atlas import AtlasContext
from patina.tex.reference.scratches3d import scratches3d as ref_scratches3d


@pytest.fixture(scope="module")
def ev():
    return get_evaluator()[0]


def run(ev, pos, nrm, params, density, out="out", seed=3):
    """Render scratches3d on the given maps (H, W, 3) with texel density (texels per metre)."""
    h, w = pos.shape[:2]
    cov = np.ones((h, w), np.float32)
    ctx = AtlasContext(texel_density=density, coverage=cov, island_id=np.ones((h, w), np.uint32))
    nodes = [{"id": "p", "type": "__feed__"}, {"id": "n", "type": "__feed__"},
             {"id": "s", "type": "scratches3d", "params": params,
              "inputs": {"position": "p.out", "normal": "n.out"}}]
    doc = {"patina_ir": 1, "wrap": False, "seed": seed, "nodes": nodes, "outputs": {"o": f"s.{out}"}}
    feeds = {"p": {"out": (_v4(pos), "Vec3")}, "n": {"out": (_v4(nrm), "Vec3")}}
    return ev.evaluate(doc, size=(w, h), feeds=feeds, atlas=ctx).fields["o"]


def _v4(a):
    o = np.zeros(a.shape[:2] + (4,), np.float32)
    o[..., :3] = a
    return o


def wall(n, tpu, origin=(0.3, 0.0, 0.2)):
    """A vertical wall facing -Y: column -> +X, row -> -Z (texel centres), n x n texels."""
    j, i = np.mgrid[0:n, 0:n].astype(np.float64)
    pos = np.zeros((n, n, 3))
    pos[..., 0] = origin[0] + (i + 0.5) / tpu
    pos[..., 1] = origin[1]
    pos[..., 2] = origin[2] - (j + 0.5) / tpu
    nrm = np.zeros((n, n, 3))
    nrm[..., 1] = -1.0
    return pos.astype(np.float32), nrm.astype(np.float32)


def floor_map(n, tpu):
    j, i = np.mgrid[0:n, 0:n].astype(np.float64)
    pos = np.stack([(i + 0.5) / tpu, (j + 0.5) / tpu, np.zeros_like(i)], -1)
    nrm = np.zeros((n, n, 3))
    nrm[..., 2] = 1.0
    return pos.astype(np.float32), nrm.astype(np.float32)


def cylinder(n, radius, h0, height, a0, a1):
    """Unwrapped cylinder (axis +Z): columns run over angles a0..a1, rows over height."""
    j, i = np.mgrid[0:n, 0:n].astype(np.float64)
    a = a0 + (a1 - a0) * (i + 0.5) / n
    z = h0 + height * (1.0 - (j + 0.5) / n)
    pos = np.stack([radius * np.cos(a), radius * np.sin(a), z], -1)
    nrm = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], -1)
    return pos.astype(np.float32), nrm.astype(np.float32)


BASE = {"density": 300.0, "seed": 5}


def test_matches_reference_on_a_wall(ev):
    pos, nrm = wall(128, 1024.0)
    for params in (dict(BASE), dict(BASE, bundle_size=6, fan=8.0, breakup=0.8, taper=0.5,
                                    spread=180.0, width=0.002)):
        g = run(ev, pos, nrm, params, 1024.0)
        decl = get_registry().lookup("scratches3d")
        full = decl.full_params(params)
        ctx = Context(size=(128, 128), seed=3, wrap=False, texel_density=1024.0)
        r = ref_scratches3d(ctx, {"position": pos, "normal": nrm}, decl.kernel_values(full, ctx))
        assert (r["out"] > 0.05).mean() > 0.02          # a real test: scratches are there
        assert np.abs(g - r["out"]).max() < 1e-4


def test_same_position_same_value_and_no_step_at_a_uv_cut(ev):
    """A cylinder unwrapped as one island and as two (halves swapped, one flipped): every texel gets
    the value of the same 3D point; across the cut of the one-island layout the step is an ordinary
    interior step."""
    n, r = 128, 0.06
    full_pos, full_nrm = cylinder(n, r, 0.0, 0.2, 0.0, 2 * math.pi)
    params = dict(BASE, density=800.0, direction=(0.3, 0.2, 1.0), width=0.004)
    one = run(ev, full_pos, full_nrm, params, n / (2 * math.pi * r))
    # two islands: right half first, then the left half mirrored top to bottom
    pos2 = np.concatenate([full_pos[:, n // 2:], full_pos[::-1, :n // 2]], 1)
    nrm2 = np.concatenate([full_nrm[:, n // 2:], full_nrm[::-1, :n // 2]], 1)
    two = run(ev, pos2, nrm2, params, n / (2 * math.pi * r))
    back = np.concatenate([two[::-1, n // 2:], two[:, :n // 2]], 1)
    assert np.array_equal(back, one)
    assert one.max() > 0.3
    # the cut at angle 0 / 2 pi: last column next to the first one
    wrapped = np.concatenate([one, one[:, :1]], 1)
    steps = np.abs(np.diff(wrapped, axis=1))
    assert steps[:, -1].mean() <= 1.5 * steps[:, :-1].mean() + 1e-6


def _grad_ratio(a):
    gx = np.abs(np.diff(a, axis=1)).mean()   # across columns (+X on the wall)
    gy = np.abs(np.diff(a, axis=0)).mean()   # across rows (-Z on the wall)
    return gx / gy


def test_direction_on_a_wall_and_random_on_a_floor(ev):
    pos, nrm = wall(256, 1024.0)
    p = dict(BASE, spread=0.0, bundle_size=1, width=0.001, breakup=0.0)
    vertical = run(ev, pos, nrm, dict(p, direction=(0.0, 0.0, 1.0)), 1024.0)
    horizontal = run(ev, pos, nrm, dict(p, direction=(1.0, 0.0, 0.0)), 1024.0)
    assert _grad_ratio(vertical) > 8.0          # lines run down the wall: they change across x
    assert _grad_ratio(horizontal) < 1 / 8.0
    fpos, fnrm = floor_map(256, 1024.0)          # the floor faces along +Z: random directions
    rnd = run(ev, fpos, fnrm, dict(p, direction=(0.0, 0.0, 1.0), density=600.0), 1024.0)
    assert 0.6 < _grad_ratio(rnd) < 1.6


def test_density_scales_coverage(ev):
    pos, nrm = wall(512, 256.0)                  # 2 m x 2 m
    p = dict(BASE, bundle_size=1, breakup=0.0, width=0.004)
    lo = run(ev, pos, nrm, dict(p, density=40.0), 256.0).mean()
    hi = run(ev, pos, nrm, dict(p, density=160.0), 256.0).mean()
    assert 2.8 < hi / lo < 5.0, (lo, hi)


def test_width_in_metres(ev):
    """Width is metres: twice the width gives twice the line area, and the same width at 1024 and
    2048 texels per metre covers the same area of the wall."""
    p = dict(BASE, bundle_size=1, breakup=0.0, depth=(1.0, 1.0), density=600.0)
    from patina.tex.reference.scratches3d import cell_size
    assert cell_size(0.65 * 0.15 + 0.002) == cell_size(0.65 * 0.15 + 0.004)   # same strokes
    pos, nrm = wall(256, 1024.0)
    a = run(ev, pos, nrm, dict(p, width=0.004), 1024.0).mean()
    b = run(ev, pos, nrm, dict(p, width=0.008), 1024.0).mean()
    assert 1.7 < b / a < 2.3, (a, b)
    pos2, nrm2 = wall(512, 2048.0)
    c = run(ev, pos2, nrm2, dict(p, width=0.004), 2048.0)
    assert abs(c.mean() - a) / a < 0.08
    # hairlines thinner than a texel: widened and dimmed, so the average still holds
    lo = run(ev, pos, nrm, dict(p, width=0.0004), 1024.0)
    hi = run(ev, pos2, nrm2, dict(p, width=0.0004), 2048.0)
    down = hi.reshape(256, 2, 256, 2).mean(axis=(1, 3))
    assert abs(down.mean() - lo.mean()) / lo.mean() < 0.15
    assert np.abs(down - lo).mean() < 0.1 * np.abs(lo - lo.mean()).mean() + 0.01


def test_seed_and_determinism(ev):
    pos, nrm = wall(128, 1024.0)
    a = run(ev, pos, nrm, dict(BASE), 1024.0)
    b = run(ev, pos, nrm, dict(BASE), 1024.0)
    c = run(ev, pos, nrm, dict(BASE, seed=6), 1024.0)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    ids = run(ev, pos, nrm, dict(BASE), 1024.0, out="id")
    assert np.all(ids[a == 0] == 0) and len(np.unique(ids[a > 0])) > 5


def test_too_many_strokes_per_cell_is_e205(ev):
    pos, nrm = wall(32, 1024.0)
    with pytest.raises(EvaluationError) as e:
        run(ev, pos, nrm, dict(BASE, density=20000.0, length=(0.1, 0.3)), 1024.0)
    d = e.value.diagnostics[0]
    assert d["code"] == "E205" and "at most 32" in d["message"] and "Lower density" in d["message"]


ASSET = '''
body = box(size=(0.6, 0.3, 0.2), anchor="bottom_center", bevel=0.004, material="paint")
prop = mesh(parts=[body], bake=["ao"])
s = scratches3d(prop.position, prop.normal_ws, density=300, length=(0.02, 0.12), seed=4)
material(base=surface(albedo=mix("#8a2a20", "#b8a58c", s), roughness=0.45 - 0.15 * s), layers=[
    layer("scratches", surface(albedo="#b8a58c", roughness=0.3), mask=s.smoothstep(0.1, 0.4),
          height=subtract(depth=0.00005))])
'''


def test_w310_hint_names_scratches3d():
    r = compile_asset(ASSET.replace("s = scratches3d(prop.position, prop.normal_ws, density=300, "
                                    "length=(0.02, 0.12), seed=4)", "s = scratches()"), "t.asset")
    w = [d for d in r.diagnostics if d.code == "W310"]
    assert w and "scratches3d(prop.position, prop.normal_ws" in w[0].hint


def test_asset_use_has_no_w310():
    r = compile_asset(ASSET, "t.asset")
    assert r.ok, format_text(r.diagnostics)
    assert not [d for d in r.diagnostics if d.code == "W310"]
    node = next(n for n in r.ir["nodes"] if n["type"] == "scratches3d")
    assert node["params"]["length"] == [0.02, 0.12]
