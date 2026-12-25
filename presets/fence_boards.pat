# Weathered fence boards on a 2 m strip: silvered grain with cathedral figure and knots, nails on two rails, rust runs
t     = planks(count=(9, 1), direction="y", joints=False, gap=0.006, bevel=0.003, wear=0.7, height_var=0.1, seed=1)   # full-height boards
w     = wood_grain(uv=t.uv, id=t.id, ring_scale=13, ring_warp=0.45, fiber_scale=300, fiber_strength=0.6, knots=0.35, checks=0.3, seed=5)
r1, r2 = tile_random(t.id, seed=2).value, tile_random(t.id, seed=3).value
grey  = ramp(w.grain, [(0, "#4b4540"), (0.4, "#766f67"), (0.7, "#969087"), (1, "#b3ada3")])   # eroded early wood dark, late wood stands
grey  = grey * mix("#e8dccd", "#ffffff", r2) * (0.82 + 0.22 * r1)
wood  = surface(albedo=mix(mix(grey, "#4a3b30", w.knots * 0.7) * (1 - 0.7 * w.checks), "#1c1a17", t.edge.smoothstep(0.5, 0.9)),
                roughness=0.92 - 0.12 * w.grain, height=t.height * 0.65 + 0.35 * w.height * (1 - t.gap))
nails = points([(0, 0.17), (0, 0.83)], repeat=(9, 1), size=0.004, jitter=0.002, profile="flat", seed=8)
runs  = trickle(nails, length=0.15, spacing=0.003, chance=0.9, width=0.004, variation=0.8, seed=9)
foot  = tiles(count=(1, 1), gap=0, bevel=0, align="edge").uv.y.smoothstep(0.6, 1.0)
lich  = colonies(density=foot * (1 - t.edge), size=0.05, levels=2, amount=0.25, form="rosette", lobes=0.6, porosity=0.4,
                 grain=0.005, feather=0.5, seed=10)
material(relief=0.005, tile="x", tile_size=2.0, base=wood, layers=[
    layer("algae", surface(albedo="#6c7150", roughness=0.85), mask=(foot * w.grain).levels(0.1, 0.7) * 0.6),
    layer("rust", surface(albedo="#7a4c30", roughness=0.8), mask=max(nails, runs.out, 0.5 * runs.halo),
          blend_albedo="multiply", small=True),                                 # nail heads and their runs
    layer("lichen", surface(albedo=mix("#7f8a72", "#a3a990", lich.interior), roughness=0.9), mask=lich.mask,
          height=add(thickness=0.05)),
])
