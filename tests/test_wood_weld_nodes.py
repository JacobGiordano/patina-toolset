"""Node-specific checks for planks (its options), wood_grain and weld_seam that the generated property
tests cannot see: exact wraps, one region per board, grain that stops at every board edge, welds that
sit on the panel borders of tiles(). The generated tests compare both devices with the numpy reference;
test_cpu_and_gpu_agree compares the two directly where the machine has both."""

import numpy as np
import pytest

from patina.core.evaluator import Evaluator
from patina.core.registry import get_registry
from patina.testing import properties as P

N = 256


@pytest.fixture(scope="module")
def ev(gpu_device):
    return Evaluator(gpu_device)


def render(ev, name, px=N, inputs=None, **params):
    d = get_registry().lookup(name)
    return P.run_node(ev, d, d.full_params(params), inputs or {}, (px, px))


def regions(ids):
    """Number of 4-connected wrapped regions per id value."""
    lab = np.arange(ids.size, dtype=np.int64).reshape(ids.shape)
    while True:
        new = lab
        for sh, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            new = np.where(np.roll(ids, sh, ax) == ids, np.minimum(new, np.roll(new, sh, ax)), new)
        if np.array_equal(new, lab):
            return {int(v): len(np.unique(lab[ids == v])) for v in np.unique(ids)}
        lab = new


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def border_ratio(a, axis):
    """Mean step over the tile border / the largest mean step between any two neighbouring lines."""
    a = np.moveaxis(a, axis, 0).astype(np.float64)
    inside = np.abs(np.diff(a, axis=0)).mean(axis=1)
    return np.abs(a[0] - a[-1]).mean() / inside.max()


# --------------------------------------------------------------------------- planks


@pytest.mark.parametrize("direction", ["x", "y"])
@pytest.mark.parametrize("params,boards", [
    ({"width_var": 0.6}, 16),
    ({"stagger": 0.5, "length_var": 0.0}, 16),
    ({"stagger": 0.33, "length_var": 0.5, "width_var": 0.3}, 16),
    ({"joints": False}, 8),
    ({"joints": False, "width_var": 0.8}, 8),
])
def test_every_board_is_one_region(ev, params, boards, direction):
    """Over the tile border too: a board cut at the border would count as two regions."""
    count = (2, 8) if direction == "x" else (8, 2)
    ids = render(ev, "planks", 128, count=count, direction=direction, seed=5, **params)["id"]
    r = regions(ids)
    assert len(r) == boards and 0 not in r and set(r.values()) == {1}, r


def test_endless_boards_wrap_exactly(ev):
    """joints=False: nothing but uv.x changes along a board, so the tile border cannot show."""
    o = render(ev, "planks", joints=False, width_var=0.5, seed=3, wear=0)
    for n in ("height", "edge", "gap", "id"):
        assert (o[n] == o[n][:, :1]).all(), n
    assert np.allclose(o["uv"][..., 0], (np.arange(N) + 0.5) / N, atol=1e-6)


@pytest.mark.parametrize("width_var", [0.0, 0.3, 0.8])
def test_board_widths_vary_and_fill_the_tile(ev, width_var):
    ids = render(ev, "planks", 512, count=(1, 8), joints=False, width_var=width_var, seed=9)["id"][:, 0]
    widths = np.array([(ids == v).sum() for v in np.unique(ids)]) / (512 / 8)
    assert len(widths) == 8 and widths.sum() == 8.0
    assert widths.min() >= 1 - width_var - 0.04 and widths.max() <= 1 + width_var + 0.04
    if width_var == 0:
        assert np.ptp(widths) == 0
    else:
        assert np.ptp(widths) > 0.4 * width_var


def test_stagger_steps_the_joints(ev):
    """stagger=0.5 without length_var: joints of every other row line up, half a board apart."""
    ids = render(ev, "planks", count=(2, 4), length_var=0.0, stagger=0.5)["id"]
    rows = [ids[int((j + 1.0) * N / 4) % N] for j in range(4)]           # the middle of each row
    cuts = [set(np.nonzero(r != np.roll(r, 1))[0]) for r in rows]
    assert cuts[0] == cuts[2] and cuts[1] == cuts[3] and all(len(c) == 2 for c in cuts)
    assert {(c + N // 4) % N for c in cuts[0]} == cuts[1]


def test_gap_is_the_crisp_trench(ev):
    """gap: 1 in the trench, 0 on bevel and face; edge also ramps over the bevel; height 0 in the trench."""
    o = render(ev, "planks", 512, count=(1, 8), joints=False, gap=0.016, bevel=0.012, height_var=0.0, wear=0)
    gap, edge = o["gap"][:, 0], o["edge"][:, 0]
    assert abs(gap.sum() / 512 - 8 * 0.016) < 1e-3                       # its width is `gap`
    assert ((gap > 0) & (gap < 1)).sum() <= 2 * 8                       # at most one soft texel per side
    assert edge[gap == 1].min() == 1.0 and o["height"][:, 0][gap == 1].max() == 0.0
    ramp = (edge > 0.02) & (edge < 0.98)
    assert ramp.sum() >= 8 * 2 * 4 and gap[ramp].max() < 1.0


def test_direction_y_is_the_same_layout_turned(ev):
    p = {"width_var": 0.4, "stagger": 0.25, "seed": 7}
    a, b = render(ev, "planks", count=(2, 6), **p), render(ev, "planks", count=(6, 2), direction="y", **p)
    for n in ("height", "edge", "gap"):
        assert np.array_equal(a[n].T, b[n]), n
    assert np.array_equal(a["uv"].transpose(1, 0, 2)[..., ::-1], b["uv"])


@pytest.mark.parametrize("params", [{}, {"joints": False, "width_var": 0.4}])
def test_wear_only_takes_wood_away(ev, params):
    """Layout, id and uv stay; the trench is never narrower and no board higher than the exact one."""
    p = dict(count=(2, 6), seed=4, **params)
    old, new = render(ev, "planks", 512, wear=0, **p), render(ev, "planks", 512, wear=1, **p)
    for n in ("id", "uv", "parity"):
        assert np.array_equal(old[n], new[n]), n
    assert (new["gap"] >= old["gap"] - 1e-6).all() and new["gap"].mean() > 1.2 * old["gap"].mean()
    inside = old["gap"] == 0
    assert new["height"][inside].mean() < old["height"][inside].mean()


def test_wear_wraps_and_differs_from_board_to_board(ev):
    o = render(ev, "planks", 512, count=(2, 6), joints=False, wear=1.0, seed=3, height_var=0.0)
    for axis in (0, 1):
        assert border_ratio(o["height"], axis) <= 1.1
    trench = np.stack([o["gap"][(o["id"] == v)].reshape(-1, 512).sum(0) for v in np.unique(o["id"])[:1]])
    assert trench.std() > 0.3                                            # the gap is not one width


# --------------------------------------------------------------------------- wood_grain

GRAIN = {"knots": 0.4, "checks": 0.5, "ring_warp": 0.6, "seed": 11}


def boards(ev, px=N, **params):
    o = render(ev, "planks", px, **params)
    return {"uv": o["uv"], "id": o["id"]}


@pytest.mark.parametrize("direction", ["x", "y"])
@pytest.mark.parametrize("layout", ["sheet", "endless", "jointed"])
def test_grain_wraps(ev, layout, direction):
    along = 1 if direction == "x" else 0
    if layout == "sheet":
        inputs, p = {}, {"direction": direction}
    else:
        count = (2, 5) if direction == "x" else (5, 2)
        inputs, p = boards(ev, 512, count=count, direction=direction, joints=layout == "jointed"), {}
    o = render(ev, "wood_grain", 512, inputs, **GRAIN, **p)
    for n in ("grain", "height"):
        for axis in (along, 1 - along):
            assert border_ratio(o[n], axis) <= 1.1, (n, axis)


def test_grain_never_crosses_a_board_edge(ev):
    """Lines of texels right beside each other: nearly the same inside a board, unrelated over its edge."""
    count = (1, 6)
    inputs = boards(ev, 512, count=count, joints=False)
    g = render(ev, "wood_grain", 512, inputs, knots=0.0, checks=0.0, fiber_scale=64, fiber_strength=0.2,
               seed=4)["grain"]
    ids = inputs["id"][:, 0]
    # detail along the board only: the mean of a line says nothing about the grain running on
    inside, across = [], []
    for y in range(512):
        (inside if ids[y] == ids[y - 1] else across).append(corr(g[y], g[y - 1]))
    assert len(across) == 6
    assert np.median(inside) > 0.65                 # measured 0.73: the finest fibres are new on every line
    assert np.abs(across).mean() < 0.35, across


def test_each_id_has_its_own_grain(ev):
    """Same place, same uv, other id: another board. A board changes only with its own id."""
    inputs = boards(ev, count=(1, 4), joints=False)
    a = render(ev, "wood_grain", N, inputs, **GRAIN)
    ids = inputs["id"].copy()
    board = ids == 2
    ids[board] = 77
    b = render(ev, "wood_grain", N, {"uv": inputs["uv"], "id": ids}, **GRAIN)
    for n in a:
        assert np.array_equal(a[n][~board], b[n][~board]), n
    assert abs(corr(a["grain"][board], b["grain"][board])) < 0.3
    assert not np.array_equal(a["knots"][board], b["knots"][board])


def test_auto_direction_follows_the_boards(ev):
    """The grain runs along the longer side of each board, whichever way the boards lie."""
    def across_to_along(o, along):
        steps = [np.abs(np.diff(o["grain"].astype(np.float64), axis=ax)).mean() for ax in (0, 1)]
        return steps[1 - along] / steps[along]

    p = {"knots": 0.0, "checks": 0.0}
    assert across_to_along(render(ev, "wood_grain", N, boards(ev, count=(1, 5)), **p), 1) > 4
    assert across_to_along(render(ev, "wood_grain", N, boards(ev, count=(5, 1), direction="y"), **p), 0) > 4
    assert across_to_along(render(ev, "wood_grain", N, **p), 1) > 4                       # a sheet: along x
    assert across_to_along(render(ev, "wood_grain", N, direction="y", **p), 0) > 4


@pytest.mark.parametrize("ring_warp", [0.0, 1.0])
def test_sheet_has_no_closed_rings(ev, ring_warp):
    """Oil-spill contours are rings that turn back. On a sheet every growth ring runs from border to
    border, so each line across the grain meets the same number of them."""
    g = render(ev, "wood_grain", 1024, fiber_strength=0.0, knots=0.0, checks=0.0, ring_strength=1.0,
               ring_scale=5, ring_warp=ring_warp)["grain"]
    late = g > 0.5 * (g.min() + g.max())
    starts = (late & ~np.roll(late, 1, axis=0)).sum(axis=0)
    assert starts.min() == starts.max(), (starts.min(), starts.max())
    assert 13 <= starts[0] <= 27                       # 5 per quarter tile, give or take a third


def test_grain_switches(ev):
    inputs = boards(ev, count=(1, 5))
    o = render(ev, "wood_grain", N, inputs, knots=0.0, checks=0.0)
    assert o["knots"].max() == 0 and o["checks"].max() == 0
    o = render(ev, "wood_grain", N, inputs, knots=1.0, checks=1.0)
    assert o["knots"].max() > 0.9 and o["checks"].max() > 0.9
    assert o["height"][o["checks"] > 0.95].mean() < 0.1                          # splits go down


def test_wood_grain_is_refused_in_an_atlas():
    from patina.core.registry import AtlasUnsupported, Context

    d = get_registry().lookup("wood_grain")
    types = tuple((n, str(t)) for n, t in d.outputs.items())
    with pytest.raises(AtlasUnsupported, match="triplanar"):
        d.plan(Context(size=(64, 64), seed=0, wrap=False, types=types), d.full_params({}), set())


# --------------------------------------------------------------------------- weld_seam


@pytest.mark.parametrize("start,end,shift", [
    ((0.0, 0.5), (1.0, 0.5), (0.25, 0.0)),
    ((0.5, 0.0), (0.5, 1.0), (0.5, 0.5)),            # onto the image border
    ((0.0, 0.0), (1.0, 1.0), (0.25, 0.5)),           # corner to corner
    ((0.0, 0.0), (1.0, -1.0), (0.5, 0.25)),
    ((0.2, 0.3), (0.6, 0.55), (0.5, 0.5)),           # ends, over the border
    ((0.5, 0.5), (0.5, 0.5), (0.5, 0.5)),            # a tack weld in the corner
])
def test_weld_tiles(ev, start, end, shift):
    """Moving the seam moves the picture, round the tile: nothing is lost at the border. (The halo's
    ragged edge belongs to the tile, so it is checked for its wrap in the generated tests.)"""
    p = {"width": 0.06, "ripple_spacing": 0.02, "rough": 0.0, "spatter": 0.0}     # both belong to the tile too
    a = render(ev, "weld_seam", start=start, end=end, **p)
    b = render(ev, "weld_seam", start=tuple(np.add(start, shift)), end=tuple(np.add(end, shift)), **p)
    roll = (int(shift[1] * N), int(shift[0] * N))
    assert a["bead"].max() == 1.0
    for n in ("height", "bead", "toe"):
        d = np.abs(np.roll(a[n], roll, (0, 1)) - b[n])
        assert np.quantile(d, 0.999) <= 2e-3 and d.max() <= 0.05, n


@pytest.mark.parametrize("align", ["center", "edge"])
@pytest.mark.parametrize("panels", [(2, 3), (3, 0), (0, 1)])
def test_panel_welds_sit_on_the_borders_of_tiles(ev, panels, align):
    w = render(ev, "weld_seam", 512, panels=panels, align=align, width=0.03, wander=0.001, spatter=0.0)
    uv = render(ev, "tiles", 512, count=tuple(max(c, 1) for c in panels), align=align, gap=0.0, bevel=0.0)["uv"]
    dist = np.full((512, 512), np.inf)                                   # texels to the nearest border
    for i, c in enumerate(panels):
        if c:
            dist = np.minimum(dist, np.minimum(uv[..., i], 1 - uv[..., i]) * 512 / c)
    half = 0.015 * 512
    assert w["bead"][dist < 0.6 * half].min() == 1.0
    assert w["bead"][dist > 1.7 * half].max() == 0.0


def test_ripple_count(ev):
    """An endless seam has a whole number of ripples, tile width / ripple_spacing."""
    h = render(ev, "weld_seam", 512, width=0.06, width_var=0.0, wander=0.0, ripple_spacing=1 / 32,
               ripple_depth=0.8, rough=0.0)["height"][256].astype(np.float64)
    crease = (h < np.roll(h, 1)) & (h <= np.roll(h, -1)) & (h < 0.8)
    assert crease.sum() == 32


def test_weld_anatomy(ev):
    """Raised bead, a groove below the plate along both sides, a halo that hugs the bead."""
    width, halo_width = 0.04, 0.02
    o = render(ev, "weld_seam", 512, width=width, width_var=0.0, wander=0.0, halo_width=halo_width, undercut=1.0,
               rough=0.0, spatter=0.0)
    y = np.abs(np.arange(512) + 0.5 - 256) / 512                         # tile widths from the seam
    plate = y > width / 2 + 2 * halo_width
    assert np.allclose(o["height"][plate], 0.25) and o["halo"][plate].max() == 0 and o["toe"][plate].max() == 0
    assert o["height"][250:262].min() > 0.4 and o["height"].max() > 0.9
    for side in (slice(0, 256), slice(256, 512)):
        assert o["height"][side].min() < 0.12 and o["toe"][side].max() > 0.8 and o["halo"][side].max() > 0.8
        assert 0.3 < (o["halo"][side].max(axis=0) > 0.5).mean()          # most of the way along
    assert o["halo"][o["bead"] == 1].max() == 0
    assert np.ptp((o["halo"][:256] > 0.3).sum(axis=0)) >= 3              # its outer edge is ragged
    assert render(ev, "weld_seam", halo_width=0.0)["halo"].max() == 0


def test_rough_weld_is_no_spring(ev):
    """By default no two stretches of the seam repeat, and the creases are not all equally deep."""
    p = dict(width=0.06, width_var=0.0, wander=0.0, ripple_spacing=1 / 32, spatter=0.0)
    old, new = render(ev, "weld_seam", 512, rough=0.0, **p), render(ev, "weld_seam", 512, **p)

    def repeat(h):                                                       # how well the middle line predicts itself a ripple on
        line = h[250:262].mean(axis=0).astype(np.float64)
        return corr(line, np.roll(line, 16))

    assert repeat(old["height"]) > 0.5 and repeat(new["height"]) < 0.25, (repeat(old["height"]), repeat(new["height"]))
    edge = lambda o: (o["bead"][:256] > 0.5).sum(axis=0)                 # noqa: E731  half width per column
    assert np.ptp(edge(new)) >= np.ptp(edge(old)) + 2


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("params", [{}, {"rough": 1.0, "spatter": 1.0}, {"panels": (2, 1), "rough": 1.0, "spatter": 1.0},
                                    {"start": (0.0, 0.0), "end": (1.0, 1.0)}])
def test_welds_wrap(ev, params, seed):
    """No step over the border is larger than the largest one inside. At 1024 px: a break would stay, the step of a
    crease that happens to lie there halves with every doubling (measured 0.0029, 0.0014, 0.00066 at 512, 1024, 2048)."""
    o = render(ev, "weld_seam", 1024, seed=seed, **params)
    for n, a in o.items():
        for axis in (0, 1):
            assert border_ratio(a, axis) <= 1.0, (n, axis)


@pytest.mark.parametrize("params", [{"panels": (2, 1)}, {"start": (0.2, 0.3), "end": (0.6, 0.55)}])
def test_spatter_thins_out_away_from_the_seam(ev, params):
    p = dict(width=0.04, wander=0.0, width_var=0.0, halo_width=0.0, rough=0.0, **params)
    a, b = render(ev, "weld_seam", 512, spatter=0.0, **p), render(ev, "weld_seam", 512, spatter=1.0, **p)
    drops = (b["bead"] > 0.5) & (a["bead"] == 0)
    assert drops.any() and (b["height"][drops] > a["height"][drops]).all() and b["height"][drops].max() < a["height"].max()
    near = a["bead"] > 0                                                 # grow the seam by one bead width at a time
    share = []
    for _ in range(3):
        grown = near
        for _ in range(20):
            grown = grown | np.roll(grown, 1, 0) | np.roll(grown, -1, 0) | np.roll(grown, 1, 1) | np.roll(grown, -1, 1)
        share.append(drops[grown & ~near].mean())
        near = grown
    assert share[0] > share[1] >= share[2] and share[2] < 0.3 * share[0], share


# --------------------------------------------------------------------------- all three


EXTREMES = {
    "planks": [{"count": (1, 1)}, {"count": (64, 64), "gap": 0.05, "bevel": 0.05}, {"width_var": 0.8, "length_var": 0.9}],
    "wood_grain": [{"ring_scale": 40.0, "fiber_scale": 1024, "ring_warp": 1.0, "knots": 1.0, "checks": 1.0},
                   {"ring_scale": 1.0, "fiber_scale": 16, "ring_strength": 0.0, "fiber_strength": 0.0},
                   {"knots": 1.0, "knot_size": 0.03, "ring_strength": 1.0, "fiber_strength": 1.0}],
    "weld_seam": [{"width": 0.004, "ripple_spacing": 0.001}, {"width": 0.1, "ripple_spacing": 0.05, "width_var": 1.0},
                  {"panels": (32, 32), "halo_width": 0.1, "wander": 0.02}, {"start": (-1.0, -1.0), "end": (2.0, 1.7)},
                  {"start": (0.3, 0.3), "end": (0.3, 0.3), "undercut": 1.0, "ripple_depth": 1.0}],
}
CASES = [(n, i) for n, ps in EXTREMES.items() for i in range(len(ps))]


@pytest.mark.parametrize("name,i", CASES)
@pytest.mark.parametrize("px", [16, 128])
def test_finite_and_in_range_at_the_limits(ev, name, i, px):
    inputs = boards(ev, px, count=(1, 3)) if name == "wood_grain" else {}
    for n, a in render(ev, name, px, inputs, **EXTREMES[name][i]).items():
        assert np.isfinite(a).all(), n
        if n != "id":
            assert a.min() >= 0.0 and a.max() <= 1.0, (n, a.min(), a.max())


@pytest.fixture(scope="module")
def both():
    from patina.core.device import DeviceSelectionError, default_device

    recs = []
    for spec in ("cpu", "gpu"):
        try:
            recs.append(default_device(spec))
        except DeviceSelectionError as e:
            pytest.skip(f"needs a CPU and a GPU adapter: {e}")
    if recs[1][0].adapter_type == "CPU":
        pytest.skip("no GPU adapter (or too little free VRAM)")
    return [Evaluator(dev) for _, dev, _ in recs]


@pytest.mark.parametrize("name", ["planks", "wood_grain", "weld_seam"])
def test_cpu_and_gpu_agree(both, name):
    p = {"planks": {"width_var": 0.4, "stagger": 0.3}, "wood_grain": GRAIN, "weld_seam": {"panels": (2, 1)}}[name]
    inputs = boards(both[0], count=(2, 5)) if name == "wood_grain" else {}
    a, b = (render(e, name, N, inputs, **p) for e in both)
    for n in a:
        d = np.abs(a[n].astype(np.float64) - b[n])
        assert np.quantile(d, 0.999) <= 1e-3 and d.mean() <= 1e-5, (n, d.max())
