"""Edge-distance bake (patina/mesh/edges.py): GPU against the numpy reference, the analytic thin lid, and the
leaks a simpler rule lets through."""

from __future__ import annotations

import numpy as np
import pytest

from mesh_helpers import ASSETS, blender_or_skip, cache_dir  # noqa: F401
from patina.mesh import edges, raster, uv
from patina.testing import mesh_samples

RES = 512
A, B, H, T = 0.15, 0.10, 0.06, 0.003          # thin_lid() defaults; thin_lid.asset builds the same lid
CAP = 0.05
TOL = 2e-5                                     # float32 positions, metres


@pytest.fixture(scope="module")
def lid(gpu_device):
    lay = uv.pack(mesh_samples.thin_lid(), RES, padding=4)
    maps = raster.rasterize(lay.mesh, RES, device=gpu_device)
    return lay.mesh, maps, edges.edge_distance(lay.mesh, maps, device=gpu_device)


def regions(maps):
    """Covered texels of the lid by face: outer top, outer walls (x and y), inner ceiling, inner walls."""
    cov = maps["coverage"] > 0
    p = maps["position"].astype(np.float64)
    n = maps["normal_ws"].astype(np.float64)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    ax, ay = np.abs(x), np.abs(y)
    r = {
        "outer_top": cov & (n[..., 2] > 0.99),
        "inner_ceiling": cov & (n[..., 2] < -0.99) & (z > H / 2),
        "outer_wall_x": cov & (np.abs(n[..., 0]) > 0.99) & (np.abs(ax - A) < 1e-4),
        "outer_wall_y": cov & (np.abs(n[..., 1]) > 0.99) & (np.abs(ay - B) < 1e-4),
        "inner_wall_x": cov & (np.abs(n[..., 0]) > 0.99) & (np.abs(ax - (A - T)) < 1e-4),
        "inner_wall_y": cov & (np.abs(n[..., 1]) > 0.99) & (np.abs(ay - (B - T)) < 1e-4),
    }
    for k, m in r.items():
        assert m.sum() > 50, f"no texels on {k}"
    return r, x, y, z, ax, ay


def analytic(maps):
    """Expected (convex, concave) per region for the lid (see docs/mesh-bake.md, the thin-lid test)."""
    r, x, y, z, ax, ay = regions(maps)
    ai, bi, hi = A - T, B - T, H - T
    cap = np.full(x.shape, CAP)
    exp = {
        # the four outer top edges only; inner corners and ceiling edges are other faces' business
        "outer_top": (np.minimum(A - ax, B - ay), cap),
        # top edge, rim edge, the two vertical corners of this wall
        "outer_wall_x": (np.minimum.reduce([H - z, z, B - ay]), cap),
        "outer_wall_y": (np.minimum.reduce([H - z, z, A - ax]), cap),
        # under the top: the rim is hi away (> cap); concave ceiling edges all round
        "inner_ceiling": (cap, np.minimum(ai - ax, bi - ay)),
        # the inner rim edge below; the ceiling edge above and the inner vertical corners
        "inner_wall_x": (z, np.minimum(hi - z, bi - ay)),
        "inner_wall_y": (z, np.minimum(hi - z, ai - ax)),
    }
    return r, {k: (np.minimum(c, CAP), np.minimum(k2, CAP)) for k, (c, k2) in exp.items()}


def test_lid_sharp_edges():
    m = mesh_samples.thin_lid()
    assert m.n_sharp == 24 and int(m.sharp_convex.sum()) == 16


def test_gpu_matches_reference(lid):
    mesh, maps, e = lid
    rc, rk = edges.reference_edge_distance(mesh, maps)
    assert np.abs(e.convex - rc).max() < 1e-6
    assert np.abs(e.concave - rk).max() < 1e-6
    cov = maps["coverage"] > 0
    assert np.all(e.convex[~cov] == 0) and np.all(e.concave[~cov] == 0)
    assert e.convex[cov].max() <= CAP and e.concave[cov].min() >= 0


@pytest.mark.parametrize("face", ["outer_top", "outer_wall_x", "outer_wall_y", "inner_ceiling",
                                  "inner_wall_x", "inner_wall_y"])
def test_thin_lid_analytic(lid, face):
    """Every texel of every face of the lid equals its analytic distance: no edge reaches across the 3 mm
    shell (the inner lip onto the outer faces, the outer edges onto the inner ones)."""
    _, maps, e = lid
    r, exp = analytic(maps)
    sel = r[face]
    c, k = exp[face]
    assert np.abs(e.convex[sel] - c[sel]).max() < TOL, face
    assert np.abs(e.concave[sel] - k[sel]).max() < TOL, face


def test_plan_rule_alone_leaks(lid):
    """Why the axis rule exists: with only the plan's both-normals rule, the inner vertical corner edges
    (concave) reach the outer top near its corners, and the outer vertical corner edges (convex) reach the
    inner ceiling; with "either normal" far more texels change."""
    mesh, maps, e = lid
    r, _ = analytic(maps)
    pc, pk = edges.reference_edge_distance(mesh, maps, require_both=True, axis_rule=False)
    assert (pk[r["outer_top"]] < CAP - 1e-4).sum() > 100           # concave leak onto the outer top
    assert pk[r["outer_top"]].min() < 2 * T                         # as close as the shell is thick
    assert (pc[r["inner_ceiling"]] < CAP - 1e-4).sum() > 100       # convex leak onto the inner ceiling
    ec, ek = edges.reference_edge_distance(mesh, maps, require_both=False, axis_rule=True)
    cov = maps["coverage"] > 0
    changed_plan = int(((np.abs(pc - e.convex) > 1e-6) | (np.abs(pk - e.concave) > 1e-6))[cov].sum())
    changed_either = int(((np.abs(ec - e.convex) > 1e-6) | (np.abs(ek - e.concave) > 1e-6))[cov].sum())
    assert changed_either > changed_plan > 0


def test_settings_change_the_maps(lid, gpu_device):
    mesh, maps, e = lid
    e2 = edges.edge_distance(mesh, maps, edges.EdgeSettings(max_distance=0.02), device=gpu_device)
    cov = maps["coverage"] > 0
    assert e2.convex[cov].max() <= 0.02 + 1e-7
    assert np.allclose(np.minimum(e.convex, 0.02)[cov], e2.convex[cov], atol=1e-6)
    with pytest.raises(ValueError):
        edges.edge_distance(mesh, maps, edges.EdgeSettings(max_distance=0), device=gpu_device)
    assert e["edge_convex"] is e.convex and e["edge_concave"] is e.concave


def test_grid_is_exact_on_many_segments(gpu_device):
    """The cylinder (many short segments, several grid cells) through the grid equals the brute force."""
    lay = uv.pack(mesh_samples.cylinder(), 256, padding=4)
    maps = raster.rasterize(lay.mesh, 256, device=gpu_device)
    e = edges.edge_distance(lay.mesh, maps, device=gpu_device)
    rc, rk = edges.reference_edge_distance(lay.mesh, maps)
    assert np.abs(e.convex - rc).max() < 1e-6 and np.abs(e.concave - rk).max() < 1e-6
    assert e.segments == lay.mesh.n_sharp


def test_mesh_without_sharp_edges(gpu_device):
    """No sharp edges: every covered texel is at the cap."""
    from patina.mesh.frozen import from_arrays

    m = mesh_samples.thin_lid()
    a = dict(m.arrays())
    for k in [k for k in a if k.startswith("sharp_")]:
        a[k] = a[k][:0]
    hdr = dict(m.header)
    hdr["counts"] = dict(hdr["counts"], E=0)
    m2 = from_arrays(a, hdr)
    lay = uv.pack(m2, 128, padding=2)
    maps = raster.rasterize(lay.mesh, 128, device=gpu_device)
    e = edges.edge_distance(lay.mesh, maps, device=gpu_device)
    cov = maps["coverage"] > 0
    assert np.all(e.convex[cov] == np.float32(CAP)) and np.all(e.concave[cov] == np.float32(CAP))


@pytest.mark.usefixtures("cache_dir")
def test_worker_built_thin_lid(gpu_device):
    """The same lid made by Blender's boolean (thin_lid.asset): same analytic distances, no leak."""
    blender_or_skip()
    from patina.mesh import pipeline as PL

    st = PL.prepare_file(str(ASSETS / "thin_lid.asset"), bakes=["edge_convex", "edge_concave"])
    assert st.mesh.n_sharp == 24
    r, exp = analytic(st.maps)
    for face in r:
        c, k = exp[face]
        sel = r[face]
        assert np.abs(st.edges.convex[sel] - c[sel]).max() < TOL, face
        assert np.abs(st.edges.concave[sel] - k[sel]).max() < TOL, face
    rc, rk = edges.reference_edge_distance(st.mesh, st.maps)
    assert np.abs(st.edges.convex - rc).max() < 1e-6 and np.abs(st.edges.concave - rk).max() < 1e-6
