# Dried mud: plates that each tilt a little their own way and dry to their own shade
c     = fractures(scale=6, width=0.006, width_var=0.6, wiggle=0.6, branches=0.5, detail=18, seed=1)
r     = tile_random(c.id, seed=1).value                # one value per plate
tx    = tile_random(c.id, seed=2).value - 0.5
ty    = tile_random(c.id, seed=3).value - 0.5
tilt  = 0.5 * (c.uv.x * tx + c.uv.y * ty)               # a plane per plate: one edge up, the other down
curl  = 1 - (c.dist / 0.035).clamp(0, 1)                # rims lift where a plate meets a crack
tone  = mix(mix("#7c6750", "#ab946f", r), "#c2ad8a", 0.5 * curl * curl)   # rims dry paler
mud   = surface(albedo=tone * (0.9 + 0.2 * fbm(freq=12, octaves=5, seed=4)), roughness=0.9,
                height=0.5 + tilt + 0.12 * fbm(freq=32, seed=5) + 0.15 * curl * curl)
gap   = surface(albedo="#35291e", roughness=0.95)
material(relief=0.012, base=mud, layers=[
    layer("cracks", gap, mask=c, height=subtract(depth=0.8)),
])
