"""material(tile="x"): a strip that repeats across but not down.

Neighbourhood filters, normals and ao clamp at the top and bottom edge; generators and the
re-indexing transforms (offset, repeat) stay periodic; tiling materials are untouched.
"""

from __future__ import annotations

import numpy as np
import pytest

from patina.core.diagnostics import format_text
from patina.core.evaluator import EvaluationError, Evaluator
from patina.core.registry import common_wgsl, get_registry
from patina.lang.interp import compile_recipe

N = 128

# a band along the bottom edge only: the vertical position in the tile (0 at the top, 1 at the bottom)
POS = 'pos = tiles(count=(1, 1), gap=0, bevel=0, align="edge").uv.y\n'
BAND = POS + "band = pos.smoothstep(0.9, 0.95)\n"


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def doc_of(src: str, tile: str | None = "x"):
    mat = f', tile="{tile}"' if tile else ""
    r = compile_recipe(src + f'material(base=surface(albedo="#808080", height=out){mat})\n')
    assert r.ok, format_text(r.diagnostics)
    return r.ir


def field(ev, src: str, tile: str | None, name: str = "out", n: int = N) -> np.ndarray:
    res = ev.evaluate(doc_of(src, tile), size=(n, n), outputs=[name])
    return np.asarray(res.fields[name], np.float64)


# ------------------------------------------------------------------ language and IR


def test_tile_x_goes_into_the_ir_and_default_leaves_it_out():
    strip = doc_of("out = fbm(freq=4, seed=1)\n", "x")
    assert strip["tile"] == "x"
    mat = [n for n in strip["nodes"] if n["type"] == "material"][0]
    assert mat["params"]["tile"] == "x"
    for tile in (None, "xy"):
        d = doc_of("out = fbm(freq=4, seed=1)\n", tile)
        assert "tile" not in d          # IR (and its hash) unchanged for tiling materials
        mat = [n for n in d["nodes"] if n["type"] == "material"][0]
        assert "tile" not in mat["params"]


@pytest.mark.parametrize("bad", ['"y"', '"strip"', "1"])
def test_tile_bad_value_is_e205(bad):
    r = compile_recipe(f'material(base=surface(albedo="#808080"), tile={bad})\n')
    errs = [d for d in r.diagnostics if d.code == "E205"]
    assert errs and '"x"' in errs[0].hint


def test_bad_tile_in_ir_is_e216(ev):
    d = doc_of("out = fbm(freq=4, seed=1)\n", "x")
    d["tile"] = "y"
    with pytest.raises(EvaluationError) as e:
        ev.evaluate(d, size=(64, 64), outputs=["out"])
    assert "E216" in str(e.value)


def test_common_wgsl_clamp_block_swaps_exactly_the_y_axis():
    plain, strip = common_wgsl(False), common_wgsl(True)
    assert plain.count("// ---- y axis (begin) ----") == 1
    assert "clamp(p, 0, n - 1)" not in plain.split("// ---- y axis (begin) ----")[1].split("(end)")[0]
    assert strip.count("fn wrap_coord_y(") == 1 and "return clamp(p, 0, n - 1);" in strip
    from patina.tex.nodes.tiles import TILES_K

    v = TILES_K.clamp_y_variant()
    assert v is TILES_K.clamp_y_variant() and v.name.endswith("+clamp_y") and v.clamp_y
    assert v.source_hash() != TILES_K.source_hash()
    assert "fn wrap_coord_y(p: i32, n: i32) -> i32 {\n    return clamp(p, 0, n - 1);" in v.source()


# ------------------------------------------------------------------ filters clamp, generators wrap


def test_blur_of_a_bottom_band_does_not_reach_the_top(ev):
    src = BAND + "out = band.blur(0.03)\n"
    xy, strip = field(ev, src, None), field(ev, src, "x")
    assert xy[0].mean() > 0.2                   # tiling: the band wraps over the top edge
    assert strip[0].max() < 1e-4                # strip: the top row is clean
    assert strip[-1].mean() > 0.9               # and the bottom edge stays full (clamped, not faded)
    assert np.allclose(xy[40:80], strip[40:80], atol=1e-6)   # away from the edges: the same


def test_seep_up_from_the_bottom_stays_at_the_bottom(ev):
    src = BAND + "out = seep(band, angle=-90, length=0.3, seed=2)\n"
    strip = field(ev, src, "x")
    assert strip[: N // 3].max() < 1e-4
    assert strip[-1].mean() > 0.9


def test_smear_down_does_not_carry_the_bottom_edge_round_to_the_top(ev):
    # runs from a ledge at the bottom of the tile: tiling carries them over the edge into the top rows
    src = BAND + "out = smear(band, angle=90, length=0.3)\n"
    xy, strip = field(ev, src, None), field(ev, src, "x")
    assert xy[5].mean() > 0.05
    assert strip[: N // 2].max() < 1e-4
    assert strip[-1].mean() > 0.9


def test_distance_does_not_cross_the_top_and_bottom_edge(ev):
    src = BAND + "out = distance(band)\n"
    xy, strip = field(ev, src, None), field(ev, src, "x")
    assert strip[0].mean() > 2 * xy[0].mean()   # far from the band at the top of a strip


def test_material_normal_and_ao_have_no_seam_line_at_the_ends(ev):
    # a height that ramps up the strip: tiling sees a cliff between the bottom and the top row
    src = POS + "out = pos\n"
    def nz(tile):
        res = ev.evaluate(doc_of(src, tile), size=(N, N), outputs=["normal", "ao"])
        return np.asarray(res.fields["normal"], np.float64)[..., 2], np.asarray(res.fields["ao"], np.float64)
    (nxy, axy), (ns, as_) = nz(None), nz("x")
    mid = ns[N // 2].mean()
    assert nxy[0].mean() < mid - 0.05 or nxy[-1].mean() < mid - 0.05   # tiling: a steep line at the edge
    assert abs(ns[0].mean() - mid) < 0.02 and abs(ns[-1].mean() - mid) < 0.02
    assert as_.min() >= axy.min() - 1e-6


def test_generators_and_offset_stay_periodic_in_a_strip(ev):
    src = "g = fbm(freq=4, seed=3)\nout = g.offset(shift=(0.1, 0.5)).repeat(2)\n"
    xy, strip = field(ev, src, None), field(ev, src, "x")
    assert np.array_equal(xy, strip)


def test_tiling_material_unchanged_by_the_strip_code(ev):
    src = BAND + "out = band.blur(0.03)\n"
    a = field(ev, src, None)
    b = field(ev, src, "xy")
    assert np.array_equal(a, b)


# ------------------------------------------------------------------ sheet


def test_sheet_shows_a_strip_as_one_row(ev, tmp_path_factory):
    from patina.preview import material as M
    from patina.preview import sheet as S

    src = BAND + "out = band.blur(0.02)\n"
    d = doc_of(src, "x")
    res = ev.evaluate(d, size=(64, 64), outputs=M.material_outputs(d))
    pm = M.from_eval(d, res)
    assert pm.strip
    titles = [t for _, t in S.material_panels(pm, type("T", (), {"lo": 0.0, "hi": 1.0})(), 64)]
    assert S.STRIP_TILED_TITLE in titles
    st = {"albedo": {"components": {"": {"min": 0.2, "max": 0.2, "mean": 0.2}}}}
    assert any("strip" in line for line in S.channel_lines(pm, st))


# ------------------------------------------------------------------ tiles(align="edge")


def run_node(ev, name, n=128, **params):
    from patina.testing import properties as P

    d = get_registry().lookup(name)
    return P.run_node(ev, d, d.full_params(params), {}, (n, n))


@pytest.mark.parametrize("name,row_offset", [("tiles", 0.0), ("tiles", 0.5), ("tiles", 0.25)])
def test_align_edge_is_the_default_layout_shifted_half_a_cell(ev, name, row_offset):
    # count 4 x 4 at 128 px: half a cell is 16 texels, so the shift is exact; it wraps like the default.
    # The default layout has id 1 with its top-left corner at (0.5 / count[0], -0.5 / count[1]).
    kw = dict(count=(4, 4), row_offset=row_offset, gap=0.01, bevel=0.01, height_var=0.3, seed=5, wear=0.0)   # wear lies on the tile
    c = run_node(ev, name, align="center", **kw)
    e = run_node(ev, name, align="edge", **kw)
    for out in ("height", "edge", "uv", "parity", "id"):
        assert np.allclose(e[out], np.roll(c[out], (16, -16), axis=(0, 1)), atol=2e-5), out


def test_align_edge_puts_borders_on_the_image_edge(ev):
    t = run_node(ev, "tiles", count=(2, 1), gap=0.02, bevel=0.0, align="edge")
    assert t["edge"][:, 0].min() > 0.99 and t["edge"][0, :].min() > 0.99      # gap on the image edge
    assert t["edge"][:, 64].min() > 0.99                                       # and at x = 1/2
    uv = t["uv"]
    assert uv[0, 0, 0] < 0.02 and uv[0, 0, 1] < 0.02                           # uv (0, 0) top-left
    assert uv[-1, 10, 1] > 0.98                                                # v = 1 at the bottom
    ids = np.asarray(t["id"])
    assert ids[5, 5] == 1 and ids[5, 70] == 2


def test_default_alignment_is_documented_where_agents_look():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    d = get_registry().lookup("tiles").doc
    assert "align=\"edge\"" in d and "image (0.25, 0.5)" in d
    guide = (root / "patina" / "guide_layers.md").read_text()
    lang = (root / "docs" / "language.md").read_text()
    assert 'align="edge"' in guide and 'align="edge"' in lang
    assert 'tile="x"' in guide and 'tile="x"' in lang


# ------------------------------------------------------------------ points


def test_points_draws_one_mark_per_position_with_list_ids(ev):
    pos = [(0.25, 0.45), (0.75, 0.45), (0.5, 0.9)]
    out = run_node(ev, "points", 128, positions=pos, size=0.03)
    h, ids = out["height"], np.asarray(out["id"])
    for k, (x, y) in enumerate(pos):
        px, py = int(x * 128), int(y * 128)
        assert h[py, px] > 0.99 and ids[py, px] == k + 1
    assert h[10, 10] == 0.0 and ids[10, 10] == 0
    # flat profile by default: a mask (0 or 1 away from the anti-aliased rim)
    assert ((h > 0.02) & (h < 0.98)).sum() < 0.6 * (h > 0.5).sum()


def test_points_wrap_across_the_border(ev):
    out = run_node(ev, "points", 128, positions=[(0.0, 0.0)], size=0.05)
    h = out["height"]
    for y, x in ((0, 0), (0, 127), (127, 0), (127, 127)):
        assert h[y, x] > 0.99
    assert abs(h.sum() - np.pi * (0.05 * 128) ** 2) < 0.05 * h.sum()   # one whole disc, in 4 parts


def test_points_jitter_moves_marks_within_range(ev):
    a = run_node(ev, "points", 128, positions=[(0.5, 0.5)], size=0.02, jitter=0.05, seed=3)["height"]
    ys, xs = np.nonzero(a > 0.5)
    cy, cx = ys.mean() / 128, xs.mean() / 128
    assert max(abs(cy - 0.5), abs(cx - 0.5)) <= 0.05 + 1 / 128
    assert (cy, cx) != (0.5, 0.5)


def test_points_compiles_from_a_recipe_and_checks_positions():
    ok = compile_recipe('p = points([(0.25, 0.45), (0.75, 0.45)], size=0.01)\n'
                        'material(base=surface(albedo="#808080", height=p.height))\n')
    assert ok.ok, format_text(ok.diagnostics)
    node = [n for n in ok.ir["nodes"] if n["type"] == "points"][0]
    assert node["params"]["positions"] == [[0.25, 0.45], [0.75, 0.45]]
    bad = compile_recipe('p = points([(1.25, 0.45)])\nmaterial(base=surface(albedo="#808080", height=p))\n')
    assert any(d.code == "E205" for d in bad.diagnostics)
    bad2 = compile_recipe('p = points([0.25, 0.45])\nmaterial(base=surface(albedo="#808080", height=p))\n')
    assert any(d.code == "E204" for d in bad2.diagnostics)


# ------------------------------------------------------------------ smear(length_by=...), E201


def disc(n, cx, cy, r):
    U, V = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing="xy")
    return ((U - cx) ** 2 + (V - cy) ** 2 < r * r).astype(np.float32)


def test_smear_length_by_at_the_mark_gives_each_run_its_length_and_a_fade(ev):
    from patina.testing import properties as P

    n = 128
    x = disc(n, 32, 16, 3) + disc(n, 96, 16, 3)
    lb = np.zeros((n, n), np.float32)
    lb[:, :64] = 0.3                         # the left mark's runs are short, the right one's long
    lb[:, 64:] = 1.0
    d = get_registry().lookup("smear")
    out = P.run_node(ev, d, d.full_params({"angle": 90.0, "length": 0.5, "falloff": 1.0}),
                     {"x": x, "length_by": lb}, (n, n))["out"]
    left, right = out[:, 32], out[:, 96]
    end_l = int(np.nonzero(left > 0.01)[0].max())
    end_r = int(np.nonzero(right > 0.01)[0].max())
    assert 16 + 0.3 * 64 - 4 <= end_l <= 16 + 0.3 * 64 + 4      # 0.3 x length below the mark
    assert end_r > 16 + 0.8 * 64
    # the tails fade to their end instead of stopping at full strength
    assert left[end_l - 2] < 0.15 and right[end_r - 2] < 0.15
    assert left[20] > left[26] > left[32] > 0.0


@pytest.mark.parametrize("name,first", [("streaks", "seep"), ("drips", "seep"), ("holes", "points"),
                                         ("spots", "points")])
def test_e201_points_effect_names_at_the_right_nodes(name, first):
    r = compile_recipe(f'x = {name}(fbm(freq=4, seed=1))\nmaterial(base=surface(albedo="#808080"))\n')
    e = [d for d in r.diagnostics if d.code == "E201"][0]
    assert e.data["suggestions"][0] == first
    assert "subtract" not in e.hint and f"no '{name}' node" in e.hint


# ------------------------------------------------------------------ atlas: tile="none"


def test_an_atlas_reads_across_no_border(ev):
    side = "pos = tiles(count=(1, 1), gap=0, bevel=0, align=\"edge\").uv.x\nband = pos.smoothstep(0.9, 0.95)\n"
    for body in ("out = band.blur(0.03)\n", "out = 1 - distance(band).smoothstep(0, 0.2)\n", "out = smear(band, angle=0, length=0.3)\n"):
        xy, strip, none = (field(ev, side + body, t) for t in (None, "x", "none"))
        assert xy[:, :3].mean() > 0.05 and np.allclose(strip[:, :3], xy[:, :3], atol=0.02)      # both wrap from left to right
        assert none[:, :3].max() < 1e-3 and none[:, -1].mean() > 0.9
    none = field(ev, BAND + "out = band.blur(0.03)\n", "none")                                  # and nothing from the bottom to the top
    assert none[0].max() < 1e-4 and none[-1].mean() > 0.9


def test_an_atlas_has_no_line_in_its_normals_at_the_side(ev):
    src = "pos = tiles(count=(1, 1), gap=0, bevel=0, align=\"edge\").uv.x\nout = pos\n"
    n = np.asarray(ev.evaluate(doc_of(src, "none"), size=(N, N), outputs=["normal"]).fields["normal"], np.float64)[..., 2]
    assert np.ptp(n) < 0.02


def test_the_atlas_switch_leaves_the_other_modes_alone():
    assert common_wgsl(True) == common_wgsl(True, False) and "p.x - c.x;" not in common_wgsl(True)
    assert common_wgsl(True, True).count("clamp(p.x, 0, n.x - 1)") == 2


def test_the_sheet_of_an_atlas_repeats_nothing(ev, tmp_path):
    from patina.preview import material as M
    from patina.preview import sheet as SH
    titles = {}
    for tile in (None, "x", "none"):
        doc = doc_of("pos = tiles(count=(1, 1), gap=0, bevel=0, align=\"edge\").uv.x\nout = pos\n", tile)
        pm = M.from_eval(doc, ev.evaluate(doc, size=(N, N)), name="t")
        titles[tile] = (SH.tiled(pm), SH.tiled_title(pm))
    assert titles[None][0] == titles["x"][0] == {"tiles": 2} and titles["none"] == ({"tiles": 1}, SH.ATLAS_TITLE)
