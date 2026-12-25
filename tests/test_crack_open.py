"""crack_open: what the generated node checks cannot see: drawn lines, free ends, side cracks, crumbs, resolution."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from patina.tex.reference.crack_open import crack_open

BASE = dict(width=0.012, crumb=0.012, reach=0.12, web=0.5, crooked=0.5, rough=0.5, taper=0.06, seed=3)


def crack(line, **kw):
    n, p = line.shape[0], {**BASE, **kw}
    more = p.pop("inputs", {})
    return crack_open(SimpleNamespace(size=(n, n), seed=np.uint32(1)), {"line": line, **more}, {**p, **{k: p[k] * n for k in ("width", "crumb", "reach", "taper")}})


def drawn(n=256, start=0.0, end=1.0, bright=1.0):
    """A thin line across the middle."""
    a = np.zeros((n, n), np.float32)
    a[n // 2 - n // 256:n // 2 + n // 256, int(start * n):int(end * n)] = bright
    return a


def rows(mask):
    y = np.nonzero(mask.any(1))[0]
    return (y.min(), y.max()) if len(y) else (0, -1)


def test_no_line_no_crack():
    r = crack(np.zeros((128, 128), np.float32), web=1.0)
    assert r["open"].max() == 0 and r["chip"].max() == 0 and r["gone"].max() == 0 and abs(r["height"] - 0.85).max() < 1e-3


def test_a_line_without_trimmings_stays_where_it_was_drawn():
    r = crack(drawn(), web=0.0, crooked=0.0, rough=0.0, crumb=0.0)
    lo, hi = rows(r["open"] > 0.5)
    assert (r["open"][126:130] > 0.4).all() and 124 <= lo and hi <= 131 and r["chip"].max() == 0


def test_brightness_of_the_line_is_the_width():
    wide, narrow = (crack(drawn(bright=b), web=0.0, rough=0.0, crooked=0.0, width=0.04)["open"].sum() for b in (1.0, 0.4))
    assert 0.35 < narrow / wide < 0.75


def test_it_wanders_and_opens_and_closes():
    r = crack(drawn(512), web=0.0, crumb=0.0)
    where = np.array([np.nonzero(c > 0.5)[0].mean() for c in r["open"].T if (c > 0.5).any()])
    size = np.array([c.sum() for c in r["open"].T])
    assert len(where) > 450 and 2.0 < where.std() < 40 and size.std() > 0.25 * size.mean()


def test_a_free_end_runs_out_in_a_point():
    r = crack(drawn(512, 0.2, 0.8), web=0.0, crooked=0.0, rough=0.0, crumb=0.0, width=0.03)
    size = r["open"].sum(0)
    end, middle = size[405:409].mean(), size[230:280].mean()
    assert end < 0.45 * middle and size[:90].max() == 0


def test_side_cracks_come_with_web_and_stay_within_reach():
    bare, some, many = (crack(drawn(), web=w, crooked=0.0, crumb=0.0)["open"] for w in (0.0, 0.4, 1.0))
    assert bare.sum() < some.sum() < many.sum()
    assert many[:40].max() == 0 and many[95:115].max() > 0.5
    half = np.zeros((256, 256), np.float32)
    half[:, 128:] = 1.0
    r = crack(drawn(), web=1.0, crooked=0.0, crumb=0.0, inputs={"where": half})["open"]
    assert np.array_equal(r[:, :120], bare[:, :120]) and r[:, 136:].sum() > 1.2 * bare[:, 136:].sum()


def test_crumbs_lie_beside_the_crack_and_are_shallower_than_it():
    r = crack(drawn(), web=0.0, crumb=0.03, crooked=0.2)
    beside = (r["chip"] > 0) & (r["open"] == 0)
    assert beside.mean() > 0.005 and not beside[:80].any() and r["height"][r["open"] > 0.99].mean() + 0.2 < r["height"][beside].mean() < 0.8


def test_gone_is_for_the_stones_beside_it():
    r = crack(drawn())
    assert (r["gone"] >= r["open"] - 1e-6).all() and (r["gone"] > 0.1).mean() > (r["open"] > 0.1).mean() and r["gone"][:60].max() < 0.2


def test_dist_grows_away_from_the_crack():
    d = crack(drawn(), web=0.0, crooked=0.0, rough=0.0)["dist"]
    assert d[126:130].max() < 0.01 and np.all(np.diff(d[132:250].mean(1)) > 0) and abs(d[192].mean() - 0.24) < 0.02


def test_the_same_crack_at_another_resolution():
    a, b = (crack(drawn(n, 0.1, 0.9)) for n in (512, 2048))
    for name in ("open", "gone", "height", "dist"):
        small = b[name].reshape(512, 4, 512, 4).mean((1, 3))
        assert np.abs(small - a[name]).mean() < 0.012, name
    assert abs(b["open"].mean() / a["open"].mean() - 1) < 0.12
