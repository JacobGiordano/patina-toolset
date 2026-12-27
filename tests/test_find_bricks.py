"""patina measure --rows bricks: walls drawn here, so the right answer is known (patina/preview/bricks.py)."""

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import gaussian_filter

from patina.cli import main
from patina.lang import compile_file, compile_recipe
from patina.preview import bricks as B
from patina.preview import measure as M

CLAY, LIME = np.array([140, 88, 66]), np.array([190, 178, 150])


def wall(n=512, rows=16, across=4, joint=6, clay=CLAY, lime=LIME, pair=False, light=0.0, hide=(), seed=1, soft=0):
    """Running bond, or (pair) a long and a short one in turn; each brick its own shade. light: bricks are brighter at the top. hide: rows whose head joints are painted over"""
    rng = np.random.default_rng(seed)
    y, x = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    high, wide = n / rows, n / across
    row = (y // high).astype(int)
    at = (x + (row % 2) * wide / 2) % n
    k = (at // wide).astype(int) * 2
    inside = at % wide
    joints = inside < joint
    if pair:
        second = inside >= wide * 0.66
        joints |= second & (inside < wide * 0.66 + joint)
        k = k + second
    joints &= ~np.isin(row, hide)
    joints |= y % high < joint
    shade = rng.uniform(0.75, 1.2, (rows, 2 * across))[row, k]
    im = clay * shade[..., None] * np.exp(-light * ((y % high) / high - 0.5 - joint / high / 2))[..., None]
    grain = rng.normal(0, 5, (n, n))
    if soft:
        grain = gaussian_filter(grain, soft, mode="wrap") * 3.5 * soft
    im = np.where(joints[..., None], lime, im) + grain[..., None]
    return np.clip(im, 0, 255).astype(np.uint8)


def save(path, a):
    Image.fromarray(a).save(path)
    return path


@pytest.mark.parametrize("kw, many", [
    (dict(), 64), (dict(lime=np.array([60, 55, 50])), 64), (dict(pair=True, across=3), 96), (dict(rows=9, across=3), 27), (dict(clay=np.array([200, 196, 190]), lime=np.array([120, 118, 112])), 64)],
    ids=("light joints", "dark joints", "long and short", "large", "white bricks"))
def test_every_brick_is_found_without_being_told_how_the_joints_look(tmp_path, kw, many):
    if kw.get("rows") == 9:
        kw = {**kw, "n": 504}
    m = M.measure(save(tmp_path / "w.png", wall(**kw)), rows="bricks")
    assert len(m.pieces) == many and not any(p.guess for p in m.pieces)
    high = np.median([np.ptp(p.pts[:, 1]) for p in m.pieces]) / M.S
    course = 1 / kw.get("rows", 16)
    assert abs(m.course - course) < 0.03 * course and 0.65 * course < high < 0.95 * course


def test_joints_nobody_can_see_are_laid_in_step_and_marked(tmp_path):
    m = M.measure(save(tmp_path / "w.png", wall(hide=(5, 6))), rows="bricks")
    assert 60 <= len(m.pieces) <= 68 and 6 <= sum(p.guess for p in m.pieces) <= 14


def test_a_window_is_left_out_and_the_wall_goes_on_behind_it(tmp_path):
    a = wall()
    a[128:320, 128:320] = (30, 60, 160)
    m = M.measure(save(tmp_path / "w.png", a), rows="bricks", without=[(128, 128, 320, 320)])
    assert 58 <= len(m.pieces) <= 70 and abs(m.course - 1 / 16) < 0.003
    clay = m.wall.clay
    assert (clay[..., 0] > clay[..., 2]).all()                                      # nothing blue in the clay


def test_light_is_taken_out_and_the_colour_stays():
    flat, lit = (wall(light=v) / 255 for v in (0.0, 0.5))
    a, b = (B.colours(v, B.find(v)) for v in (flat, lit))
    assert a.light < 0.08 and b.light > 0.3
    own, u, v = B.places(B.find(lit), 512, 512, True, True)
    out, _ = B.without_light(B.linear(lit), own, u, v, np.ones((512, 512), bool))
    top, low = (np.median((out @ B.LUM)[(own > 0) & on]) for on in (v < 0.3, v > 0.7))
    assert abs(top / low - 1) < 0.08
    assert np.abs(np.log(a.each.mean(0) / b.each.mean(0))).max() < 0.06


def test_colours_mortar_and_wander():
    c = B.colours(wall() / 255, B.find(wall() / 255))
    assert np.allclose(c.bed.mean((0, 1)), B.linear(LIME / 255), rtol=0.06)
    assert np.allclose(np.median(c.each, 0), B.linear(CLAY / 255), rtol=0.15)
    assert c.burnt_share < 0.002 and c.smeared < 0.05 and np.all(c.grain[0] < 1) and np.all(c.grain[1] > 1)


def test_iron_makes_blots_and_cracks_do_not_count():
    d = np.zeros((100, 100), bool)
    d[10:16, 10:16] = d[50:52, 10:60] = True
    assert B.blots(d, 40)[12, 12] and not B.blots(d, 40)[50, 30]


@pytest.mark.parametrize("rows", ("bricks", "bricks,light", "bricks,#beb296"))
def test_the_start_draws_the_wall_it_was_given(tmp_path, rows, capsys):
    p = save(tmp_path / "w.png", wall())
    extra = [] if rows == "bricks" else ["--rows", rows.partition(",")[2]]          # the start adds the word itself
    assert main(["start", "bricks", str(p), "-o", str(tmp_path / "o"), "--size", "512", *extra]) == 0
    assert "every field is within" in capsys.readouterr().out and f"--rows {rows}" in (tmp_path / "o" / "original.measured.pat").read_text().replace("'", "")
    assert compile_file(tmp_path / "o" / "recipe.pat", require_material=True).ok
    got = np.asarray(Image.open(tmp_path / "o" / "recipe.albedo.png").convert("RGB").resize((512, 512)), float)
    assert np.corrcoef(got.mean(-1).ravel(), wall().mean(-1).ravel())[0, 1] > 0.7


def test_no_wall_says_so(tmp_path):
    m = M.measure(save(tmp_path / "g.png", np.full((128, 128, 3), 120, np.uint8)), rows="bricks")
    assert M.recipe_text(m) and M.report(m, "x.pat")


def test_a_border_on_a_joint_still_repeats(tmp_path):
    a = gaussian_filter(wall(soft=1.5).astype(float), (1.2, 1.2, 0), mode="wrap").astype(np.uint8)
    assert M.repeats(save(tmp_path / "w.png", a)) == "both"
    assert M.repeats(save(tmp_path / "c.png", a[10:409, 7:400])) != "both"


def test_the_old_tool_names_its_successor():
    r = compile_recipe('b = brick_faces(id=tiles(count=(2, 5), gap=0).id, size=0.17)\nc = brick_faces(id=tiles(count=(2, 4), gap=0).id, size=0.17)\n'
                       'material(base=surface(albedo="#884433", roughness=0.9, height=b.height + c.height))\n')
    said = [d for d in r.diagnostics if d.code == "W208"]
    assert r.ok and len(said) == 1 and "bricks(" in said[0].hint
