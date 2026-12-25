"""masonry, recess, weather. What the generated node tests cannot say: ids, wrap, that wear does wear, and that the mortar
is a surface of its own that sags between the units."""

import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P

COURSED = dict(count=(6, 14), wear=0.6, seed=4)
RUBBLE = dict(style="rubble", count=(8, 10), length_var=0.6, gap=0.006, rounding=0.004, seed=4)


def run(ev, node, px=512, inputs=None, **params):
    d = get_registry().lookup(node)
    return P.run_node(ev, d, d.full_params(params), inputs or {}, (px, px))


def border_rank(a, axis):
    """Share of the interior lines with a larger step than the tile border's (a seam: 0)."""
    step = np.abs(a.astype(np.float64) - np.roll(a, 1, axis)).mean(1 - axis)
    return float((step[1:] > step[0]).mean())


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


@pytest.mark.parametrize("params", [COURSED, dict(COURSED, course_var=0.4, length_var=0.6), RUBBLE,
                                    dict(RUBBLE, gap=0.03)], ids=["brick", "ashlar", "rubble", "wide"])
def test_masonry_runs_on_over_the_border(ev, params):
    o = run(ev, "masonry", **params)
    for axis in (0, 1):
        inside = (o["id"] == np.roll(o["id"], 1, axis))
        line = np.take(inside, 0, axis=axis).mean()
        assert line > 0.3, "every unit ends at the tile border"
        if params.get("style") == "rubble" or axis == 1:      # courses are ruled: a bed joint may lie on any row
            for name in ("height", "gap", "film", "tone"):
                assert border_rank(o[name], axis) > 0.01, (name, axis)


@pytest.mark.parametrize("params", [COURSED, RUBBLE], ids=["brick", "rubble"])
def test_masonry_units_are_single_pieces(ev, params):
    """An id is one connected region on the torus (its pixels lie within about two units of each other)."""
    ids = run(ev, "masonry", **params)["id"]
    n = params["count"]
    seen = np.unique(ids)
    if params.get("style") == "rubble":                         # the small stones wedged in between come on top
        assert len(seen) > n[0] * n[1]
        ids = np.where(ids > n[0] * n[1], 0, ids)
        seen = np.unique(ids[ids > 0])
    assert 0.7 * n[0] * n[1] <= len(seen) <= 1.3 * n[0] * n[1]
    for i in seen:
        y, x = np.nonzero(ids == i)
        for v, c in ((x, n[0]), (y, n[1])):
            r = np.abs(np.exp(2j * np.pi * v / 512).mean())     # 1 = all at one place on the circle
            assert r > np.cos(np.pi * min(1.6 / c, 0.5)), (i, r)


def test_wear_breaks_units_and_keeps_them_in_place(ev):
    new, old = (run(ev, "masonry", **dict(COURSED, wear=w)) for w in (0.0, 0.9))
    broken = lambda o: (o["damage"] * (1 - o["gap"]) > 0.3).mean()
    assert broken(new) < 0.005 and broken(old) > 0.03           # a hair-fine rounded arris is all there is on a new unit
    assert np.array_equal(new["id"], old["id"])                 # turning wear up does not lay a new wall
    solid = lambda o: (o["gap"] < 0.5)
    assert 0.5 < solid(old).mean() < solid(new).mean()


def test_mortar_fills_the_joints(ev):
    raked, flush = (run(ev, "masonry", **dict(COURSED, mortar=m)) for m in (0.15, 0.9))
    inside = raked["gap"] > 0.9
    assert flush["height"][inside].mean() > raked["height"][inside].mean() + 0.2
    assert flush["gap"].mean() > raked["gap"].mean()            # smeared over the faces


def to_the_units(joint):
    """Distance in texels from inside the joints to the nearest unit, along x or y, round the torus."""
    best = []
    for axis in (0, 1):
        d = np.moveaxis(np.where(joint, 1e6, 0.0), axis, 0)
        n = len(d)
        for _ in range(2):
            for i in range(n):
                d[i] = np.minimum(d[i], d[i - 1] + 1)
            for i in range(n - 1, -1, -1):
                d[i] = np.minimum(d[i], d[(i + 1) % n] + 1)
        best.append(np.moveaxis(d, 0, axis))
    return np.minimum(*best)


def test_height_is_the_higher_of_units_and_mortar(ev):
    """Two surfaces, one height: the higher one, with a small bank where the mortar meets the unit."""
    for params in (COURSED, RUBBLE):
        o = run(ev, "masonry", **params)
        bank = o["height"] - np.maximum(o["units"], o["mortar"])
        assert bank.min() > -1e-4 and bank.max() < 0.02
        bare = o["gap"] < 0.02
        assert np.abs(o["height"] - o["units"])[bare].mean() < 2e-3
        assert np.abs(o["height"] - o["mortar"])[o["gap"] > 0.98].mean() < 6e-3


@pytest.mark.parametrize("mortar", [0.4, 0.55, 0.72])
def test_mortar_sags_between_the_units(ev, mortar):
    """Seen from the side the mortar is a U: high where it meets the units, lowest in the middle of the joint, the less so
    the fuller the joint. Raked joints show where the units end; a height of 0.01 is half a millimetre on a brick wall."""
    wall = dict(count=(4, 8), gap=0.03, wear=0.3, seed=3)
    joint = run(ev, "masonry", **wall, mortar=0.0)["gap"] > 0.5
    o, d = run(ev, "masonry", **wall, mortar=mortar)["mortar"], to_the_units(joint)
    deep = np.percentile(d[joint], 95)
    beside, middle = np.median(o[joint & (d <= 2)]), np.median(o[d > 0.6 * deep])     # medians: some stretches have a gap there
    assert beside - middle > 0.025 * (1 - mortar), (beside, middle)


def test_age_opens_narrow_gaps_beside_the_units(ev):
    """The dark lines round old bricks are real depth: beside a unit the mortar has come away here and there. New walls: none."""
    def gaps(wear):
        m = run(ev, "masonry", px=1024, count=(4, 8), gap=0.012, wear=wear, mortar=0.7, seed=3)
        h, closed = m["height"], m["height"]
        for f in (np.maximum, np.minimum):                      # closing over 9 x 9 texels: fills what is narrower
            for axis in (0, 1):
                closed = f.reduce([np.roll(closed, i, axis) for i in range(-4, 5)])
        return (closed - h > 0.06)[m["gap"] > 0.5].mean()       # deeper than 0.3 c, 3 mm on a brick wall
    new, old = gaps(0.0), gaps(0.7)
    assert new < 0.002 and 0.005 < old < 0.10, (new, old)


def test_units_stay_clear_until_the_mortar_floods_them(ev):
    """At normal mortar the outlines are clear: the faces are free of it, and nearly full joints smear a few units only."""
    def face_share(m):
        o = run(ev, "masonry", **dict(COURSED, mortar=m))
        uv = o["uv"]
        inner = (np.abs(uv[..., 0] - 0.5) < 0.35) & (np.abs(uv[..., 1] - 0.5) < 0.25)
        return (o["gap"][inner] > 0.5).mean()
    low, normal, full = (face_share(m) for m in (0.3, 0.55, 0.95))
    assert low < 0.01 and normal < 0.05 and full > 0.25, (low, normal, full)


def test_pits_are_on_the_units_only(ev):
    o = run(ev, "masonry", **COURSED)
    assert o["pits"][o["gap"] > 0.99].max(initial=0) < 0.02 and (o["pits"][o["gap"] < 0.1] > 0.5).any()


def _unlike(o, count):
    """How much the outlines of the units differ: the mean share of a unit that is mortar in the next one, laid over each other as well as they fit."""
    h, w = 1024 // count[1], 1024 // count[0]
    shapes = []
    for i in np.unique(o["id"]):
        m = (o["id"] == i) & (o["gap"] < 0.5)
        y, x = (np.angle(np.exp(2j * np.pi * k / 1024).sum()) * 1024 / (2 * np.pi) for k in np.nonzero(m))      # its middle, also over the border
        shapes.append(np.roll(m, (round(h / 2 - y), round(w / 2 - x)), (0, 1))[:h, :w])
    return np.mean([(a & ~b).sum() / a.sum() for a, b in zip(shapes, shapes[1:] + shapes[:1])])


def test_no_two_units_alike(ev):
    """The outlines differ, though every edge is straight: a brick wall is not one stamp repeated."""
    p = dict(px=1024, count=(4, 8), length_var=0.0, seed=2)
    old, stamped = (_unlike(run(ev, "masonry", **p, **q), (4, 8)) for q in (dict(wear=0.5), dict(wear=0.0, uneven=0.0, mortar=0.3)))
    assert old > 0.02 and old > 3 * stamped, (old, stamped)


def test_edges_of_bricks_are_straight_with_single_chips(ev):
    """No edge is wavy all along: most of it lies on one line, and what is missing is missing in a few places."""
    for name, p in (("masonry", dict(count=(4, 8), wear=0.45, uneven=0.0, length_var=0.0, mortar=0.3)), ("tiles", dict(count=(4, 8), row_offset=0.5, gap=0.01, bevel=0.008, height_var=0.15, wear=0.6))):
        o = run(ev, name, px=1024, seed=1, **p)
        on = (o["gap"] < 0.5) if name == "masonry" else (o["edge"] < 0.5)
        off = []
        for i in np.unique(o["id"]):
            m = on & (o["id"] == i)
            x = np.nonzero(m.any(0))[0]
            if x[-1] - x[0] > 300 or m[0].any() or m[-1].any():                                   # runs over the border of the tile
                continue
            for flip in (m, m[::-1]):                                                             # its upper and its lower edge, without the corners
                y = np.argmax(flip, 0)[x[0] + 30:x[-1] - 30].astype(float)
                off.append(np.abs(y - np.median(y)))
        off = np.concatenate(off)                                                                 # texels; a brick is 128 high. A wavy edge: median 1, 0.63 of it on the line
        assert np.median(off) == 0 and (off <= 1).mean() > 0.85 and off.max() > 3, (name, np.median(off), (off <= 1).mean(), off.max())


# ---- recess --------------------------------------------------------------------------------------------------------

ARCHES = dict(positions=((0.5, 0.5),), size=(0.5, 0.5), shape="arch", uneven=0.6, reveal=0.01, surround=0.03, sill=0.03)


def test_openings_run_on_over_the_border(ev):
    """An opening in the corner is one opening, not four cut pieces: its area is that of one in the middle."""
    p = dict(positions=((0.5, 0.5),), size=(0.3, 0.4), shape="arch", uneven=0.0, wear=0.0, reveal=0.01)
    mid, corner = run(ev, "recess", **p), run(ev, "recess", **dict(p, positions=((0.0, 0.0),)))
    for name in ("depth", "mask", "uv"):
        assert np.allclose(np.roll(corner[name], (256, 256), (0, 1)), mid[name], atol=2e-3), name
    crooked = run(ev, "recess", **dict(p, positions=((0.0, 0.0),), uneven=0.8))
    m = np.roll(crooked["mask"], (256, 256), (0, 1)) > 0.5
    inside = m[:, 1:] != m[:, :-1]
    assert inside[:, 255].sum() <= 2 + 2 * np.median(inside.sum(0))       # no edge along the old border


def test_no_two_openings_alike(ev):
    o = run(ev, "recess", **dict(ARCHES, positions=((0.5, 0.5),), size=(0.13, 0.3), repeat=(4, 2)))
    ids = [i for i in np.unique(o["id"]) if i]
    assert len(ids) == 8
    area = np.array([(o["id"] == i).sum() for i in ids], float)
    assert area.std() / area.mean() > 0.01 and area.min() > 0.6 * area.mean()
    same = run(ev, "recess", **dict(ARCHES, size=(0.13, 0.3), repeat=(4, 2), uneven=0.0))
    area = np.array([(same["id"] == i).sum() for i in ids], float)
    assert area.std() / area.mean() < 1e-3


def test_recess_has_a_back_and_a_slope(ev):
    o = run(ev, "recess", **ARCHES)
    assert o["depth"].max() == 1.0 and o["depth"][0, 0] == 0.0
    slope = (o["depth"] > 0.02) & (o["depth"] < 0.98)
    assert 0.005 < slope.mean() < 0.05                                    # a narrow side wall, not a soft bowl
    assert (o["surround"] * o["mask"]).max() < 0.6 and (o["sill"] > 0.5).any()


@pytest.mark.parametrize("size", [(0.2, 1.0), (1.0, 0.2)])
def test_a_part_across_the_whole_tile_meets_itself(ev, size):
    """A crooked pillar or band: the step over the border is no larger than the steps everywhere else (it used to tilt away from itself)."""
    for seed in range(6):
        d = run(ev, "recess", positions=((0.5, 0.5),), size=size, uneven=1.0, reveal=0.02, raised=True, seed=seed)["depth"]
        axis = 0 if size[1] == 1.0 else 1
        step = np.abs(d - np.roll(d, 1, axis)).max(axis=1 - axis)          # one number per line across the part
        assert step[0] <= 1.05 * step[1:].max()


def test_band_has_no_ends(ev):
    o = run(ev, "recess", positions=((0.5, 0.5),), size=(1.0, 0.1), uneven=0.0)
    assert (o["mask"][256] > 0.99).all() and (o["mask"][100] == 0).all()


def test_a_frame_of_cut_stones(ev):
    """Wedges round the arch with one in the middle on top, stones up both sides and round the corner into the opening, a sill."""
    o = run(ev, "recess", **dict(ARCHES, uneven=0.2, surround=0.06, sill=0.05, stones=0.1, reveal=0.03))
    b = o["block"]
    ids, area = np.unique(b[b > 0], return_counts=True)
    side = (ids - 1) // 256 % 8
    assert {0, 1, 3, 4} == set(side.tolist()) and (side == 3).sum() % 2 == 1
    assert area.min() > 0.15 * np.median(area) and area.max() < 6 * np.median(area)
    frame = np.maximum(o["surround"], o["sill"])
    assert (b[frame > 0.99] > 0).all() and (b[(o["mask"] > 0.99) & (o["depth"] < 0.9)] > 0).all()      # no hole where the wall shows
    assert not b[(frame == 0) & (o["mask"] == 0)].any()
    y, x = np.nonzero(b == ids[side == 3][(side == 3).sum() // 2])
    assert abs(x.mean() - 256) < 12                                       # the keystone sits in the middle


def test_a_pillar_is_a_stack_of_stones_that_goes_on_over_the_border(ev):
    o = run(ev, "recess", positions=[(0.5, 0.5)], size=(0.2, 1), stones=0.12, raised=True, seed=4)
    b = o["block"]
    assert 6 <= len(np.unique(b[b > 0])) <= 10 and (b[o["mask"] > 0.5] > 0).all()
    assert (b[0] == b[-1]).mean() > 0.95


@pytest.mark.parametrize("raised", [False, True])
def test_the_edge_breaks_off_the_side_that_stands_out(ev, raised):
    """Round an opening the wall loses material, on a pillar the pillar does; the foot of the slope stays."""
    kw = dict(positions=[(0.5, 0.5)], size=(0.4, 0.4), uneven=0, reveal=0.02, raised=raised)
    new, old = run(ev, "recess", wear=0, **kw), run(ev, "recess", wear=0.8, **kw)
    d = old["depth"] - new["depth"]
    assert (d.min() > -0.02 and d.max() > 0.1) if not raised else (d.max() < 0.02 and d.min() < -0.1)
    foot = (new["depth"] > 0) & (new["depth"] < 0.11) if raised else new["depth"] > 0.95
    assert np.abs(d[foot]).max() < 0.1


def test_masonry_lays_any_pieces(ev):
    """With id the outline of every piece is the given one, with a joint, broken edges and a face of its own; 0 stays empty."""
    y, x = np.mgrid[0:256, 0:256]
    ident = (1 + (x // 64) + 4 * (y // 32)).astype(np.uint32)
    ident[96:128] = 0
    d = get_registry().lookup("masonry")
    o = P.run_node(ev, d, d.full_params({"count": (4, 8), "gap": 0.02, "seed": 3}), {"id": ident}, (256, 256))
    assert np.array_equal(o["id"], ident)
    assert o["gap"][:, 62:66].mean() > 0.6 and o["gap"][8:24, 20:44].mean() < 0.3 and o["gap"][104:120].min() > 0.9
    whole = o["uv"][ident == 1]
    assert abs(whole.min()) < 0.02 and abs(whole.max() - 1) < 0.02


def test_mortar_slopes_from_a_proud_stone_to_one_that_lies_back(ev):
    """back moves the stones before the mortar is laid: no cliff between them, the joint lies in between."""
    y, x = np.mgrid[0:512, 0:512]
    ident, back = (1 + x // 128).astype(np.uint32), np.where(x // 128 % 2, 0.4, 0.0).astype(np.float32)
    d = get_registry().lookup("masonry")
    kw = d.full_params({"count": (4, 4), "gap": 0.02, "seed": 3, "wear": 0.2, "height_var": 0})
    o = P.run_node(ev, d, kw, {"id": ident, "back": back}, (512, 512))
    h = o["height"].mean(0)
    front, behind, joint = h[40:90].mean(), h[168:218].mean(), h[125:131].mean()
    assert 0.33 < front - behind < 0.47 and behind - 0.1 < joint < front


def test_mortar_crumbles_under_the_units_not_all_round_them(ev):
    o = run(ev, "masonry", count=(5, 12), wear=0.7, mortar=0.7, seed=4)
    m, on = o["mortar"], o["units"] - o["mortar"] > 0
    up, down = np.roll(on, 3, 0) & ~on, np.roll(on, -3, 0) & ~on                       # mortar just below a unit, just above one
    deep = m < 0.62
    assert deep[up].mean() > 1.5 * deep[down].mean()


def test_masonry_finds_the_whole_of_a_slanted_piece():
    from patina.tex.reference.masonry import given
    y, x = np.mgrid[0:128, 0:128]
    ident = np.where(np.abs((x - 64) - (y - 64)) + 3 * np.abs((x - 64) + (y - 64)) < 70, 7, 9).astype(np.uint32)
    uv = given({"rounding": 0.0, "wear": 0.0, "uneven": 0.0, "gap": 0.0}, np.uint32(1), ident, 128, 128)[5][ident == 7]
    yy, xx = np.nonzero(ident == 7)
    assert np.allclose(uv[:, 0], (xx - xx.min() + 0.5) / (np.ptp(xx) + 1), atol=1e-5) and np.allclose(uv[:, 1], (yy - yy.min() + 0.5) / (np.ptp(yy) + 1), atol=1e-5)


def test_mix_id_keeps_the_pieces_apart(ev):
    y, x = np.mgrid[0:64, 0:64]
    a, b, t = (1 + x // 16).astype(np.uint32), (y // 16).astype(np.uint32), (x >= 32).astype(np.float32)
    d = get_registry().lookup("mix_id")
    o = P.run_node(ev, d, d.full_params({}), {"a": a, "b": b, "t": t}, (64, 64))["id"]
    assert np.array_equal(o[:, :32], a[:, :32]) and not o[:16, 32:].any()
    assert len(np.unique(o[16:, 32:])) == 3 and not set(np.unique(o[16:, 32:])) & {1, 2, 3, 4}


WALL = "m = masonry(count=(6, 14), seed=3)\nw = recess(positions=[(0.5, 0.5)], size=(0.4, 0.5), reveal=0.01, seed=2)\n"


@pytest.mark.parametrize("fires,recipe", [
    (True, WALL + "h = m.height * 5 - 25 * w.depth"),
    (True, "m = tiles(count=(6, 14), row_offset=0.5, gap=0.01, bevel=0.008, height_var=0.15, wear=0.4)\nw = recess(positions=[(0.5, 0.5)], size=(0.3, 1), reveal=0.01, seed=2)\nh = m.height * 2 + 12 * w.depth"),
    (False, WALL + "b = masonry(count=(9, 20), seed=8)\nh = mix(m.height * 5, b.height * 5 - 25 * w.depth, w.mask)"),
    (False, WALL + "h = mix(m.height * 5, 0 - 25 * w.depth, w.mask)"),
    (False, WALL + "h = m.height * 5 - 0.4 * w.depth"),
])
def test_a_wall_that_runs_on_into_an_opening_is_named(fires, recipe, tmp_path, capsys, gpu_device):
    from patina import cli

    f = tmp_path / "wall.pat"
    f.write_text(recipe + '\nmaterial(relief=0.003, base=surface(albedo="#887766", roughness=0.8, height=h))\n')
    assert cli.main(["sheet", str(f), "--size", "512", "-o", str(tmp_path / "s.png")]) == 0
    said = "".join(capsys.readouterr())
    assert ("W293" in said) == fires
    assert not fires or "the joints of 'm' run on through 'w'" in said


# ---- weather -------------------------------------------------------------------------------------------------------

def ledge(size=512):
    """A flat wall with one shelf that stands out, and a grid of grooves."""
    h = np.zeros((size, size), np.float32)
    h[100:112, 100:400] = 1.0
    h[::64] -= 0.1
    return h


def test_grime_covers_the_share_asked_for(ev):
    wall = run(ev, "masonry", **COURSED)["height"]
    for amount in (0.0, 0.2, 0.5, 0.8):
        got = run(ev, "weather", inputs={"height": wall}, amount=amount)["grime"].mean()
        assert abs(got - amount) < 0.06, (amount, got)


def test_height_unit_does_not_matter(ev):
    wall = run(ev, "masonry", **COURSED)["height"]
    a, b = (run(ev, "weather", inputs={"height": (wall * k).astype(np.float32)}) for k in (1.0, 25.0))
    for name in a:
        assert np.abs(a[name] - b[name]).mean() < 2e-3, name


def test_runs_fall_from_ledges_only_downwards(ev):
    o = run(ev, "weather", inputs={"height": ledge()}, run_length=0.2)["runs"]
    below, above, beside = o[116:180, 120:380], o[20:90, 120:380], o[116:180, 420:500]
    assert below.mean() > 0.04 and above.mean() < 0.2 * below.mean() and beside.mean() < 0.2 * below.mean()
    assert run(ev, "weather", inputs={"height": ledge()}, gravity="none")["runs"][130:180].max() < 0.05


def test_grime_sits_in_hollows_and_wear_on_edges(ev):
    m = run(ev, "masonry", **dict(COURSED, mortar=0.3))
    o = run(ev, "weather", inputs={"height": m["height"]}, amount=0.4, wear=0.6)
    joint, face = m["gap"] > 0.9, m["gap"] < 0.1
    assert o["grime"][joint].mean() > 1.3 * o["grime"][face].mean()
    assert o["worn"][face].mean() > 2.0 * o["worn"][joint].mean()


def test_weather_runs_on_over_the_border(ev):
    """Over several seeds: one border in a hundred is among the strongest hundredth of all lines without being a seam."""
    shelves = ledge()
    shelves[100:112] = 1.0                                                # runs on both sides of the border
    walls = {"grime": run(ev, "masonry", **RUBBLE)["height"], "runs": shelves}
    for first, wall in walls.items():
        o = [run(ev, "weather", inputs={"height": wall}, seed=k, run_length=0.3) for k in range(5)]
        for name in ("runs",) if first == "runs" else ("grime", "worn", "drift"):
            for axis in (0, 1):
                assert np.mean([border_rank(x[name], axis) for x in o]) > 0.12, (name, axis)


def test_rain_runs_from_the_sill_not_from_the_head_of_a_window(ev):
    """Drops from the head of a deep opening fall past its back; a sill far shallower than the opening is still a ledge."""
    h = np.zeros((512, 512), np.float32)
    h[120:260, 180:330] = -25.0
    h[260:272, 160:350] = 3.0
    h += np.random.default_rng(1).normal(0, 0.15, h.shape).astype(np.float32)
    o = run(ev, "weather", inputs={"height": h}, run_length=0.3)["runs"]
    sill, back, wall = o[278:360, 170:340].mean(), o[126:255, 190:320].mean(), o[278:360, 20:120].mean()
    assert sill > 0.12 and back < 0.15 * sill and wall < 0.15 * sill


def test_a_joint_is_no_ledge(ev):
    """Grooves between units that lie in one plane start no runs, however deep."""
    h = np.zeros((512, 512), np.float32)
    for y in range(0, 512, 48):
        h[y:y + 5] = -1.0
    assert run(ev, "weather", inputs={"height": h}, scale=0.008)["runs"].mean() < 0.005


def test_runs_are_as_long_as_asked(ev):
    """Half of what starts at the ledge is left after about half the run length."""
    h = ledge()
    h[100:112] = 1.0
    r = np.mean([run(ev, "weather", inputs={"height": h}, run_length=0.4, seed=k)["runs"].mean(1) for k in range(4)], 0)
    first = r[116:122].mean()
    assert 0.25 * first < r[112 + 100:112 + 110].mean() < 0.75 * first and r[112 + 300:112 + 310].mean() < 0.3 * first


def test_dirt_and_wear_follow_the_edges_in_places_only(ev):
    """Some joints are dirty from end to end, others hardly: the share of dirty texels per joint differs a lot."""
    y, x = np.mgrid[0:512, 0:512]
    h = np.where((x % 64 < 4) | (y % 64 < 4), -1.0, 0.0).astype(np.float32)
    o = run(ev, "weather", inputs={"height": h}, amount=0.3, wear=0.8, seed=2)
    joint, edge = h < 0, (h == 0) & ((x % 64 < 8) | (y % 64 < 8) | (x % 64 > 60) | (y % 64 > 60))
    for name, where, spread in (("grime", joint, 0.12), ("worn", edge, 0.2)):         # 0.0 and 0.1 when every joint and edge had its line
        part = np.array([o[name][a:a + 128, b:b + 128][where[a:a + 128, b:b + 128]].mean() for a in range(0, 512, 128) for b in range(0, 512, 128)])
        assert part.std() > spread * part.mean(), (name, part.round(2))


def test_rounding_is_the_radius_one_sees(ev):
    """The joint used to eat it: with a wide joint the corners came out square whatever the setting said."""
    def corner(r):                                                        # share of the unit's box that is no unit: 0.86 r^2 for four round corners
        g = run(ev, "masonry", count=(2, 2), wear=0.0, uneven=0.0, mortar=0.0, length_var=0.0, course_var=0.0, gap=0.04, rounding=r)["gap"]
        return float((g > 0.5).mean())
    square, small, large = corner(0.0), corner(0.01), corner(0.05)
    assert square < small < large and large - square > 0.004


def test_mortar_curves_inside_the_joint(ev):
    """A joint is a U from brick to brick. When the mortar sinks on the rounded edge of the brick already, the joint itself is flat."""
    n, courses, gap = 1024, 6, 0.02
    o = run(ev, "masonry", px=n, count=(3, courses), gap=gap, mortar=0.7, wear=0.0, uneven=0.0, height_var=0.0, seed=4)
    rows = o["mortar"].astype(np.float64).mean(1)
    v = np.median(o["uv"][..., 1], 1)                                                 # 0 to 1 over every course
    at = [y for y in range(n) if abs(v[y] - v[y - 1]) > 0.5]                          # the middle line of every bed joint
    assert len(at) == courses
    level = np.median(o["units"])
    half = round(gap * n / 2)
    sunk = [level - np.mean([rows[(y + s * d) % n] for y in at for s in (-1, 1)]) for d in (0, half // 2, half)]
    assert sunk[0] > sunk[1] > sunk[2], "the middle of the joint is its lowest place"
    assert sunk[2] < 0.55 * sunk[0], f"{100 * sunk[2] / sunk[0]:.0f} % of the sinking lies at the brick's edge: the joint is flat"
