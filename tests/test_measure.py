"""patina measure: pictures drawn here, so the right answer is known (patina/preview/measure.py)."""

import re

import numpy as np
import pytest
from PIL import Image, ImageDraw

from patina.cli import main
from patina.lang import compile_file
from patina.preview import measure as M


def _noise(im, amount=6, seed=1):
    a = np.asarray(im.convert("RGB"), np.float32) + np.random.default_rng(seed).normal(0, amount, (im.height, im.width, 1))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _bricks(path, hide_from=999):
    """128 px, courses of 8 px, bricks of 16 px, every second course moved by half a brick, joints 1 px"""
    im = Image.new("RGB", (128, 128), "#8c5a41")
    d = ImageDraw.Draw(im)
    for row in range(16):
        y = row * 8
        if y < hide_from:
            d.line([(0, y), (127, y)], fill="#c0b090")
            for x in range((row % 2) * 8, 128, 16):
                d.line([(x, y), (x, y + 7)], fill="#c0b090")
    _noise(im).save(path)


def test_bricks_are_counted_and_lie_right(tmp_path):
    _bricks(tmp_path / "a.png")
    m = M.measure(tmp_path / "a.png", rows="light")
    assert abs(len(m.pieces) - 128) <= 4
    size = np.array([np.ptp(p.pts, axis=0) / 2 for p in m.pieces])                  # S is 2 x the original
    assert np.allclose(np.median(size, 0), (15, 7), atol=1.2)
    at = np.array([p.pts.mean(0) / 2 for p in m.pieces])
    row = np.round((at[:, 1] - 4.5) / 8)
    off = (at[:, 0] - 8.5 - 8 * (row % 2) + 8) % 16 - 8
    assert np.percentile(np.abs(off), 90) < 1.2
    assert not any(p.guess for p in m.pieces)


def test_a_smear_beside_a_joint_is_no_brick_and_a_course_with_hidden_joints_has_no_giants(tmp_path):
    _bricks(tmp_path / "a.png")
    im = Image.open(tmp_path / "a.png").convert("RGB")
    d = ImageDraw.Draw(im)
    for x, y in ((19, 0), (67, 16), (109, 64)):                                     # 3 px beside a joint, paler than the brick, fainter than the joint
        d.line([(x, y + 1), (x, y + 7)], fill="#ab8a70")
    for x in (40, 72, 88):                                                          # painted over: gaps of 32 and 48 px between gaps of 16
        d.line([(x, 41), (x, 47)], fill="#8c5a41")
    im.save(tmp_path / "a.png")
    m = M.measure(tmp_path / "a.png", rows="light")
    wide = np.array([np.ptp(p.pts[:, 0]) / 2 for p in m.pieces])
    assert len(m.pieces) == 128 and wide.min() > 11 and wide.max() < 19


def test_joints_that_cannot_be_seen_are_put_in_and_marked(tmp_path):
    _bricks(tmp_path / "a.png", hide_from=96)
    m = M.measure(tmp_path / "a.png", rows="light")
    low = [p for p in m.pieces if p.pts[:, 1].mean() > 2 * 98]
    assert low and all(p.guess for p in low)


def test_stones_with_wide_joints(tmp_path):
    im = Image.new("RGB", (128, 128), "#b0aa9c")
    d = ImageDraw.Draw(im)
    boxes = [(6, 8, 50, 40), (60, 6, 118, 44), (10, 52, 70, 80), (80, 54, 120, 84), (8, 92, 44, 120), (54, 90, 118, 122)]
    for b in boxes:
        d.rounded_rectangle(b, 5, fill="#4c4d4b")
    _noise(im, 10).save(tmp_path / "s.png")
    for kw in ({"pieces": "light", "joint": 14}, {"pieces": "#b0aa9c"}, {"pieces": "light", "joint": 14, "seeds": [((a + c) / 2, (b + e) / 2) for a, b, c, e in boxes]}):
        m = M.measure(tmp_path / "s.png", wrap="none", **kw)
        assert len(m.pieces) == 6, kw
        got = sorted(tuple(np.round(np.concatenate([p.pts.min(0), p.pts.max(0)]) / 2)) for p in m.pieces)
        assert np.abs(np.array(got) - np.array(sorted((a, b, c + 1, e + 1) for a, b, c, e in boxes))).max() <= 2.5, kw


def test_spots_and_lines(tmp_path):
    im = Image.new("RGB", (256, 256), "#909090")
    d = ImageDraw.Draw(im)
    spots = [(40, 40, 6), (120, 50, 6), (200, 44, 5), (60, 200, 6)]
    for x, y, r in spots:
        d.ellipse([x - r, y - r, x + r, y + r], fill="#303030")
    d.line([(20, 120), (120, 135), (235, 110)], fill="#303030", width=2)
    _noise(im, 8).save(tmp_path / "x.png")
    m = M.measure(tmp_path / "x.png", wrap="none", spots="dark", lines="dark")
    assert 4 <= len(m.spots) <= 7                                                   # the ends of the line may look like one, never the line itself
    for x, y, r in spots:
        near = min(m.spots[:4], key=lambda q: (q[0] - x) ** 2 + (q[1] - y) ** 2)
        assert np.hypot(near[0] - x, near[1] - y) < 2 and 0.6 * r < near[2] < 1.6 * r
    seen = np.zeros(256, bool)                                                      # nearly the whole line, by a few of the clearest lines, close to where it is
    for pts, *_ in m.lines[:6]:
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            for t in np.linspace(0, 1, 400):
                x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
                if abs(y - np.interp(x, [20, 120, 235], [120, 135, 110])) < 3:
                    seen[int(np.clip(x, 0, 255))] = True
    assert seen[22:234].mean() > 0.85
    assert 0.8 < m.lines[0][1] < 2                                                  # it is one to two pixels thick


def test_the_width_of_a_line_below_one_pixel(tmp_path):
    big = Image.new("RGB", (2048, 2048), "#909090")                                 # 8 pixels make one of the original
    d = ImageDraw.Draw(big)
    for y, w in ((400, 4), (1000, 8), (1600, 16)):
        d.line([(100, y), (1000, y + 60), (1950, y)], fill="#101010", width=w)
    d.rectangle([1900, 1900, 2000, 2000], fill="#101010")                           # something as dark as the inside of a crack
    _noise(big.resize((256, 256), Image.Resampling.BOX), 5).save(tmp_path / "c.png")
    m = M.measure(tmp_path / "c.png", wrap="none", lines="dark")
    for y, w in ((50, 0.5), (125, 1), (200, 2)):
        got = [q for p, q in m.lines if abs(p[:, 1].mean() - y) < 9 and np.ptp(p[:, 0]) > 60]
        assert got and 0.6 * w < max(got) < 1.6 * w, (y, w, got)


def test_grain_alone_is_no_line(tmp_path):
    grain = _noise(Image.new("RGB", (256, 256), "#77776c"), 40)
    grain.save(tmp_path / "g.png")
    assert len(M.measure(tmp_path / "g.png", lines="dark").lines) <= 3
    ImageDraw.Draw(grain).line([(10, 40), (120, 70), (245, 50)], fill="#101010", width=2)
    grain.save(tmp_path / "g.png")
    longest = M.measure(tmp_path / "g.png", lines="dark").lines[0][0]
    assert np.ptp(longest[:, 0]) > 80 and 35 < longest[:, 1].mean() < 75


def test_stones_with_speckles_cracks_and_different_brightness(tmp_path):
    rng = np.random.default_rng(3)
    im = Image.new("RGB", (256, 256), "#c8c2b4")
    d = ImageDraw.Draw(im)
    boxes = [(x + 6, y + 6, x + 78, y + 58) for y in (0, 64, 128, 192) for x in (0, 85, 170)]
    for i, b in enumerate(boxes):
        d.rounded_rectangle(b, 9, fill=("#4a4a46", "#8a877c", "#2c3036")[i % 3])
        for _ in range(25):                                                         # light speckles inside, as light as the mortar
            x, y = rng.integers(b[0] + 5, b[2] - 6), rng.integers(b[1] + 5, b[3] - 6)
            d.rectangle([x, y, x + 1, y + 1], fill="#b0aa9c")
        d.line([(b[0] + 20, b[1] + 8), (b[0] + 34, b[3] - 10)], fill="#a09a8c", width=1)
    _noise(im, 10).save(tmp_path / "s.png")
    m = M.measure(tmp_path / "s.png", wrap="none", pieces="light")
    assert len(m.pieces) == 12
    got = sorted((round(p.pts[:, 1].min() / 64), p.pts[:, 0].min(), p.pts[:, 0].max()) for p in m.pieces)
    want = sorted((round(b[1] / 64), b[0], b[2]) for b in boxes)
    assert max(abs(g[1] - w[1]) + abs(g[2] - w[2]) for g, w in zip(got, want)) < 8
    joint = m.tables["m_joint_color"][0].reshape(-1, 3) * 255                       # the mortar's own colour, not mixed with the edges
    assert np.abs(np.median(joint, 0) - (0xC8, 0xC2, 0xB4)).max() < 10
    t = M.recipe_text(m)
    assert "m_piece_size = 0.2" in t and "m_clean = " in t


def test_spots_as_a_list(tmp_path):
    im = Image.new("RGB", (256, 256), "#909090")
    d = ImageDraw.Draw(im)
    for x, y in ((64, 64), (192, 128)):
        d.ellipse([x - 5, y - 5, x + 5, y + 5], fill="#202020")
    _noise(im, 4).save(tmp_path / "p.png")
    m = M.measure(tmp_path / "p.png", wrap="none", spots="dark")
    (tmp_path / "p.measured.pat").write_text(M.recipe_text(m))
    (tmp_path / "p.pat").write_text('use("p.measured.pat")\nc = cast_concrete(ties=m_spot_at, repeat=(1, 1), tie_size=m_spot_size)\n'
                                    'material(base=surface(albedo=m_skin * (m_tone / m_clean).pow(-0.5), roughness=0.8, height=c.height))\n')
    res = compile_file(tmp_path / "p.pat", require_material=True)
    assert res.ok and not res.diagnostics, res.diagnostics
    assert "(0.25" in M.recipe_text(m) or "(0.24" in M.recipe_text(m)


def test_a_faint_level_joint(tmp_path):
    im = _noise(Image.new("RGB", (256, 256), "#a5a5a9"), 9)
    im.save(tmp_path / "w.png")
    assert M.measure(tmp_path / "w.png", level=True).level == []
    a = np.asarray(im, float).copy()
    a[101:103] -= 9                                                                 # as weak as the grain
    a[180:] -= 40                                                                   # another colour below: no joint
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(tmp_path / "w.png")
    m = M.measure(tmp_path / "w.png", level=True)
    assert len(m.level) == 1 and abs(m.level[0] - 102 / 256) < 0.006
    assert "m_level_at = [0." in M.recipe_text(m)


def _road(path, line=True):
    im = Image.new("RGB", (256, 256), "#77776c")
    if line:
        ImageDraw.Draw(im).rectangle([0, 30, 255, 50], fill="#d9a02a")
    _noise(im, 25).save(path)


def test_painted_lines_apart_from_the_ground(tmp_path):
    _road(tmp_path / "r.png")
    m = M.measure(tmp_path / "r.png", marks=True)
    t = m.tables["m_mark"][0]
    k = len(t) / 256
    assert t[int(40 * k)].min() > 0.95 and t[int(80 * k):].max() < 0.05
    assert np.abs(np.array(M.stored(m.mark)) * 255 - (0xD9, 0xA0, 0x2A)).max() < 12
    skin = m.tables["m_skin"][0][..., :3] * 255                                     # the ground goes on beneath the paint
    assert np.abs(skin - (0x77, 0x77, 0x6C)).max() < 25
    busy = m.tables["m_busy"][0]
    assert busy[int(40 * k * len(busy) / len(t))].min() > 0.3
    plain = M.measure(tmp_path / "r.png")
    assert "m_mark" not in plain.tables and any("--marks" in n for n in plain.notes)


def test_the_names_are_there_when_nothing_was_found(tmp_path):
    _road(tmp_path / "r.png", line=False)
    m = M.measure(tmp_path / "r.png", marks=True, lines="dark")
    assert m.mark is None
    m.lines = []
    (tmp_path / "r.measured.pat").write_text(M.recipe_text(m))
    (tmp_path / "r.pat").write_text('use("r.measured.pat")\nk = crack_open(m_lines.height, width=m_line_width)\n'
                                    'material(base=surface(albedo=mix(m_skin, m_mark_color, m_mark), roughness=0.8, height=k.height))\n')
    res = compile_file(tmp_path / "r.pat", require_material=True)
    assert res.ok, res.diagnostics


def test_tables_hold_the_colours_and_never_the_pixels(tmp_path):
    im = Image.new("RGB", (128, 128), "#404040")
    ImageDraw.Draw(im).rectangle([0, 0, 127, 40], fill="#d9a02a")
    im.save(tmp_path / "t.png")
    m = M.measure(tmp_path / "t.png", cells=500, shares={"paint": "#d9a02a"})
    assert m.cells == 32                                                            # one cell per 4 pixels, whatever is asked for
    paint = m.tables["m_paint"][0]
    assert paint[2, 5] > 0.95 and paint[25, 5] < 0.05
    colour = m.tables["m_color"][0]
    assert np.allclose(colour[2, 2] * 255, (0xd9, 0xa0, 0x2a), atol=1.5)
    yellow = [c for c in m.colours if c["hex"].startswith("#d")][0]
    assert "top" in yellow["where"] and 28 < yellow["share_pct"] < 36


def test_area_keeps_the_rest_out(tmp_path):
    _bricks(tmp_path / "a.png")
    m = M.measure(tmp_path / "a.png", rows="light", wrap="x", area=(0, 32, 128, 96))
    y = np.array([p.pts.mean(0)[1] / 2 for p in m.pieces])
    assert len(y) and y.min() > 32 and y.max() < 96


def test_long_boards(tmp_path):
    im = Image.new("RGB", (128, 128), "#9a8a70")
    d = ImageDraw.Draw(im)
    for y in range(0, 128, 16):
        d.line([(0, y), (127, y)], fill="#201810", width=2)
    _noise(im).save(tmp_path / "b.png")
    m = M.measure(tmp_path / "b.png", rows="dark", uncut=True)
    assert len(m.pieces) == 8


@pytest.mark.parametrize("extra", [["--rows", "light"], ["--spots", "dark", "--lines", "dark", "--share", "clay=#8c5a41"]])
def test_the_file_works_in_a_recipe(tmp_path, capsys, extra):
    _bricks(tmp_path / "wall.png")
    assert main(["measure", str(tmp_path / "wall.png"), *extra]) == 0
    said = capsys.readouterr().out
    assert "wall.measured.pat" in said and (tmp_path / "wall.measured.png").is_file()
    use = "m_pieces.mask" if "--rows" in extra else "m_clay"
    (tmp_path / "wall.pat").write_text(f'use("wall.measured.pat")\nmaterial(base=surface(albedo=m_color * (0.5 + fine_detail().tone), roughness=0.8, height={use}))\n')
    res = compile_file(tmp_path / "wall.pat", require_material=True)
    assert res.ok, res.diagnostics


def test_bad_options_are_explained(tmp_path, capsys):
    _bricks(tmp_path / "a.png")
    for extra in (["--pieces", "white"], ["--share", "paint"], ["--seeds", "1 2"], ["--area", "5,5,1,1"]):
        assert main(["measure", str(tmp_path / "a.png"), *extra]) != 0
        assert "E205" in "".join(capsys.readouterr())


def test_what_is_on_top_what_is_lost_and_what_is_beneath(tmp_path):
    im = Image.new("RGB", (128, 128), "#c8c8c4")                                    # white boards, one blue; the paint is off at the right, dark wood shows
    d = ImageDraw.Draw(im)
    d.rectangle([0, 48, 127, 63], fill="#506674")
    rng = np.random.default_rng(3)
    for x, y in zip(rng.integers(90, 124, 260), rng.integers(0, 128, 260)):
        d.rectangle([x, y, x + 3, y + 1], fill="#33302c")
    for y in range(0, 128, 16):
        d.line([(0, y), (127, y)], fill="#101010")
    im.save(tmp_path / "p.png")
    m = M.measure(tmp_path / "p.png", rows="dark", uncut=True, wrap="none")
    lost, skin, under = (m.tables[n][0] for n in ("m_lost", "m_skin", "m_under"))
    assert lost[:, 2:18].mean() < 0.05 and lost[:, 24:30].mean() > 0.25
    assert abs(skin[4, 27, 0] * 255 - 0xc8) < 14 and abs(skin[13, 4, 0] * 255 - 0x50) < 14         # the paint, also where most of it is gone
    assert under[4, 27].max() * 255 < 0x60


def test_things_can_be_left_out(tmp_path):
    im = Image.new("RGB", (128, 128), "#b0a890")
    ImageDraw.Draw(im).rectangle([40, 40, 80, 80], fill="#0000ff")
    im.save(tmp_path / "w.png")
    m = M.measure(tmp_path / "w.png", without=[(39, 39, 82, 82)])
    c = m.tables["m_color"][0] * 255
    assert np.abs(c - (0xb0, 0xa8, 0x90)).max() < 3 and m.tables["m_lost"][0].max() < 0.02


def test_shades_follow_the_original(tmp_path):
    rng = np.random.default_rng(3)
    dark, light = np.array([60, 50, 40]), np.array([190, 185, 170])
    a = (dark + (light - dark) * rng.random((128, 128, 1))).astype(np.uint8)
    Image.fromarray(a).save(tmp_path / "a.png")
    out = M.recipe_text(M.measure(tmp_path / "a.png"))
    ramp = re.search(r"def m_range\(x\):\n    return ramp\(x, (\[.*?\])\)", out).group(1)
    grey = [sum(int(c[i:i + 2], 16) for i in (1, 3, 5)) / 3 for c in re.findall(r"#[0-9a-f]{6}", ramp)]
    assert grey == sorted(grey) and grey[0] < 85 and grey[-1] > 150                 # dark to light, over the range that is there
    assert "def m_palette(id, size=0.05, seed=1):" in out and re.search(r"^m_mean = 0\.\d+", out, re.M)


def test_upright_boards_are_laid_down(tmp_path):
    im = Image.new("RGB", (128, 128), "#9a8a70")
    d = ImageDraw.Draw(im)
    for x in range(0, 128, 16):
        d.line([(x, 0), (x, 127)], fill="#201810", width=2)
    d.rectangle([100, 0, 127, 30], fill="#c02020")                                   # top right in the original
    _noise(im).save(tmp_path / "b.png")
    assert M.upright_boards(tmp_path / "b.png", "dark", None, "both")
    assert any("--upright" in n for n in M.measure(tmp_path / "b.png", rows="dark", uncut=True).notes)
    m = M.measure(tmp_path / "b.png", rows="dark", uncut=True, upright=True)
    assert len(m.pieces) == 8 and m.turns == 1 and "m_turns = 1" in M.recipe_text(m)
    c = m.tables["m_color"][0]                                                       # a quarter turn to the left: top left now
    assert c[2, 2, 1] < 0.3 < c[-3, 2, 1]


def test_pieces_in_rows_also_come_as_numbers():
    """m_boxes and m_cells, for own @pixel functions: the same pieces as m_pieces, in the same order; the cells share out the joints and leave no gap"""
    boxes = [(x + 1.5, y + 1, x + 14.5, y + 9) for y in (0, 10, 20) for x in (2, 18, 34, 50)]
    k = M.S / 64
    ps = [M.Piece(np.array([(a, b), (c, b), (c, d), (a, d)]) * k) for a, b, c, d in boxes]
    got = M.cells_of(ps, "both") / k
    want = np.array([(x, y, x + 16, y + 10) for y in (0, 10, 20) for x in (2, 18, 34, 50)], float)
    assert np.abs(got[:, [0, 2]] - want[:, [0, 2]]).max() < 1e-6                  # to the middle of the joints, also over the border
    assert np.abs(got[4:8, [1, 3]] - want[4:8, [1, 3]]).max() < 1e-6
    assert np.abs(got[:4, 1] - 1).max() < 1e-6 and np.abs(got[8:, 3] - 29).max() < 1e-6      # beside the wide free strip they keep their border
    alone = M.cells_of(ps, "none") / k
    assert np.allclose(alone[[0, 4, 8], 0], 3.5) and np.allclose(alone[[3, 7, 11], 2], 64.5)


def test_a_window_in_the_wall_is_left_out_and_the_courses_go_on_behind_it(tmp_path):
    rng = np.random.default_rng(3)
    a = np.full((128, 128, 3), (190, 180, 150), np.float64)
    for r in range(12):                                             # 12 courses of 10 and 2/3 pixels, bricks of 21 and 1/3
        for k in range(7):
            y0, x0 = round(r * 128 / 12), round((k + 0.5 * (r % 2) - 0.5) * 128 / 6)
            a[y0 + 1:round((r + 1) * 128 / 12), max(x0 + 1, 0):max(round(x0 + 128 / 6), 0)] = np.array((140, 80, 55)) + rng.normal(0, 8, 3)
    a[30:98, 20:110] = 30                                           # the window: dark glass with white bars
    a[30:98, 20:110:14] = 240
    a[30:98:11, 20:110] = 240
    p = tmp_path / "wall.png"
    Image.fromarray(np.clip(a + rng.normal(0, 4, a.shape), 0, 255).astype(np.uint8)).save(p)
    m = M.measure(p, rows="light", without=[(19, 29, 111, 99)], wrap="both")
    assert len(m.pieces) == pytest.approx(72, abs=4)
    tops = sorted({round(float(q.pts[:, 1].min()) / 2) for q in m.pieces})
    assert len(tops) <= 14 and np.median(np.diff(tops)) == pytest.approx(128 / 12, abs=1)
    t = m.tables["m_color"][0]
    assert t.min() > 0.15 and t[len(t) // 2, len(t) // 2, 0] > 1.2 * t[len(t) // 2, len(t) // 2, 2]      # brick, not glass, in the middle too


def test_the_borders_tell_which_way_a_picture_repeats(tmp_path):
    rng = np.random.default_rng(2)
    tile = np.repeat(np.repeat(rng.integers(60, 200, (16, 16, 3)), 8, 0), 8, 1).astype(np.uint8)
    ramp = np.linspace(0.3, 1, 128)
    for name, a in (("both", tile), ("x", (tile * ramp[:, None, None])), ("y", (tile * ramp[None, :, None])), ("none", tile * ramp[:, None, None] * ramp[None, :, None])):
        a = a.astype(np.float32) * 0.2 + (0 if name == "both" else 0.8) * 160 * {"both": 1, "x": ramp[:, None, None], "y": ramp[None, :, None], "none": (ramp[:, None] * ramp[None, :])[..., None]}[name]
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(tmp_path / f"{name}.png")
        assert M.repeats(tmp_path / f"{name}.png") == name
    m = M.measure(tmp_path / "x.png", wrap="auto")
    assert m.wrap == "x" and 'tile="x"' in M.report(m, "x.pat") and "do not fit" not in M.report(M.measure(tmp_path / "both.png", wrap="auto"), "b.pat")


def test_a_layout_that_is_mostly_guessed_says_so():
    box = np.array([[0, 0], [9, 0], [9, 4], [0, 4]], float)
    some = lambda guessed, of: [M.Piece(box, i < guessed) for i in range(of)]
    assert M.doubtful(some(5, 10)).startswith("5 of 10 pieces are a guess")
    assert M.doubtful(some(4, 10)) is None and M.doubtful(some(3, 4)) is None and M.doubtful([]) is None
