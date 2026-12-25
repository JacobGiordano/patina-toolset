"""Strips and atlases: what reaches in over a border, in the maps and in the previews; and small things two timed tests tripped over."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from patina.core.diagnostics import format_text
from patina.lang import compile_recipe

N = 256
Y = 'y = tiles(count=(1, 1), gap=0, bevel=0, align="edge").uv.y\nx = tiles(count=(1, 1), gap=0, bevel=0, align="edge").uv.x\n'
STAMPS = {
    "scatter": "out = scatter(density={d}, count=900, shape=\"disc\", size=0.04, seed=3).height",
    "plants": "out = plants(habit=\"grass\", density={d}, count=900, size=0.1, seed=3).leaf",
    "rocks": "out = 1 - rocks(density={d}, size=0.1, seed=3).ground",
}


@pytest.fixture(scope="module")
def ev():
    from patina.core.evaluator import get_evaluator
    return get_evaluator()[0]


def field(ev, body: str, tile: str | None) -> np.ndarray:
    mat = f', tile="{tile}"' if tile else ""
    r = compile_recipe(Y + body + f'\nmaterial(base=surface(albedo="#808080", height=out){mat})\n')
    assert r.ok, format_text(r.diagnostics)
    return np.asarray(ev.evaluate(r.ir, size=(N, N), outputs=["out"]).fields["out"], np.float64)


@pytest.mark.parametrize("node", STAMPS)
def test_stamps_do_not_reach_round_a_border_that_is_bare(ev, node):
    top = STAMPS[node].format(d="y.smoothstep(0.52, 0.5)")                          # only the upper half is covered
    tile, strip, atlas = (field(ev, top, t) for t in (None, "x", "none"))
    assert tile[-3:].mean() > 0.05 and strip[-3:].max() == 0 and atlas[-3:].max() == 0
    assert np.array_equal(strip[30:N // 2], tile[30:N // 2])                          # and nothing else has changed
    assert strip[:3].mean() > 0.5 * strip[30:N // 2].mean()                          # no bare rim along the covered edge
    left = STAMPS[node].format(d="x.smoothstep(0.52, 0.5)")
    strip, atlas = field(ev, left, "x"), field(ev, left, "none")
    assert strip[:, -3:].mean() > 0.05 and atlas[:, -3:].max() == 0                 # a strip still repeats sideways


@pytest.mark.parametrize("node", STAMPS)
def test_ground_that_is_covered_everywhere_stays_as_it_was(ev, node):
    for d in ("1", "0.5"):
        full = STAMPS[node].format(d=d)
        assert np.array_equal(field(ev, full, "x"), field(ev, full, None)) and np.array_equal(field(ev, full, "none"), field(ev, full, None))


def test_no_shadow_falls_in_from_the_other_side_of_an_atlas(ev):
    from patina.preview import gpu as G
    from patina.preview import material as M
    from patina.preview import sheet as SH
    pics = {}
    for tile in (None, "x", "none"):
        mat = f', tile="{tile}"' if tile else ""
        for side in ("x", "y"):
            doc = compile_recipe(Y + f'material(relief=0.1, base=surface(albedo="#808080", height={side}.smoothstep(0.88, 0.9)){mat})\n').ir
            pm = M.from_eval(doc, ev.evaluate(doc, size=(N, N)), name="t")
            r = G.renderer()
            ts = SH._upload(r, pm)
            panel = G.Panel(0, 0, N, ts, mode=G.MODE_LIT, light=(-0.6, -0.6, 0.5), depth=pm.depth, shadows=True, **SH.border(pm))
            pics[tile, side] = r.render(N, N, [panel]).image[..., 0].astype(float)
            G.SheetRenderer.release(ts)
    near = lambda p, side: (p[:, 2:8] if side == "x" else p[2:8]).mean()            # the ledge at the far side would shade this
    lit = pics[None, "x"][:, N // 2].mean()
    assert near(pics[None, "x"], "x") < 0.8 * lit and near(pics[None, "y"], "y") < 0.8 * lit
    assert near(pics["x", "x"], "x") < 0.8 * lit and near(pics["x", "y"], "y") > 0.95 * lit
    assert near(pics["none", "x"], "x") > 0.95 * lit and near(pics["none", "y"], "y") > 0.95 * lit


def test_id_is_a_name_like_any_other(ev):
    out = field(ev, "b = tiles(count=(4, 8), row_offset=0.5, gap=0.01, bevel=0.008, height_var=0.15, wear=0.4)\ndef own(id, seed):\n    return tile_random(id, seed=seed).value\nout = own(b.id, 3)", None)
    assert out.std() > 0.1


def test_the_command_line_reports_a_recipe_error_as_one(tmp_path):
    f = tmp_path / "bad.pat"
    f.write_text('material(base=surface(albedo=nothing))\n')
    for cmd in (["export", str(f), "-o", str(tmp_path / "o"), "--size", "64"], ["check", str(f)]):
        r = subprocess.run([sys.executable, "-m", "patina.cli", *cmd], capture_output=True, text=True, timeout=60)
        assert r.returncode == 1 and "internal error" not in r.stderr and "nothing" in r.stdout + r.stderr


def test_a_full_graphics_card_is_not_a_bug(ev, monkeypatch):
    import wgpu
    real, calls = ev._evaluate, []

    def full(*a, **k):
        calls.append(ev.pool.budget)
        if len(calls) < 3:
            raise wgpu.GPUValidationError("Validation Error\n\nCaused by:\n  In wgpuDeviceCreateTexture\n    Not enough memory left.")
        return real(*a, **k)

    monkeypatch.setattr(ev, "_evaluate", full)
    limit = ev._limit
    try:
        assert field(ev, "out = y", None).max() > 0.9 and len(calls) == 3 and calls[2] < calls[0]
    finally:
        ev._limit = limit


def test_cut_outs_come_as_a_file_of_their_own(tmp_path):
    from PIL import Image

    from patina.export import export_material_full
    f = tmp_path / "hole.pat"
    f.write_text('g = layout(units=16, parts="""\nbox 0 0 16 16\ncut box 4 4 12 12\n""")\n'
                 'material(tile="none", base=surface(albedo="#808080", height=g.height, opacity=g.mask))\n')
    files = {p.channel: p.path for p in export_material_full(str(f), tmp_path / "o", 64, "png").files}
    a = np.asarray(Image.open(files["opacity"]))
    assert a[32, 32] == 0 and a[4, 4] == 255 and np.array_equal(a, np.asarray(Image.open(files["albedo"]))[..., 3])
