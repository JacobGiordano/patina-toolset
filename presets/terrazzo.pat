# Terrazzo: angular marble chips of a few fixed colours in a cement matrix, ground flat and polished
w1    = worley(scale=12, bend=0.25, seed=1)            # broken marble: straight breaks, but never ruled
w2    = worley(scale=36, bend=0.25, seed=2)
r1    = tile_random(w1.id, seed=3).value
r2    = tile_random(w2.id, seed=4).value
chip1 = (w1.border - 0.25 * tile_random(w1.id, seed=5).value).smoothstep(0.1, 0.11)
chip2 = (w2.border - 0.3 * r2).smoothstep(0.1, 0.12) * (1 - chip1.blur(0.004)).threshold(0.9)
pick  = [(0, "#e4dfd5"), (0.45, "#3a3836"), (0.65, "#9a4a38"), (0.85, "#bfa77c")]
vein  = 0.85 + 0.25 * fbm(freq=48, octaves=5, seed=8)
matrix = surface(albedo=mix("#b3ada2", "#c7c1b6", fbm(freq=64, octaves=5, seed=6)), roughness=0.3,
                 height=0.5 + 0.02 * fbm(freq=64, seed=7))
material(relief=0.002, base=matrix, layers=[
    layer("small chips", surface(albedo=ramp(r2, pick, interpolation="constant") * vein,
          roughness=0.15), mask=chip2),
    layer("large chips", surface(albedo=ramp(r1, pick, interpolation="constant") * vein,
          roughness=0.15), mask=chip1),
])
