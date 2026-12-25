# Diamond tread plate: two crossed lozenge bars per cell, tops polished by feet, grime in the flats
a     = shape(shape="lozenge", size=(0.6, 0.15), roundness=0.9, rotation=45)
c     = shape(shape="lozenge", size=(0.6, 0.15), roundness=0.9, rotation=-45, center=(0, 0))
bar   = repeat(max((-a.sdf).smoothstep(0, 0.05), (-c.sdf).smoothstep(0, 0.05)), count=8)
wear  = bar.smoothstep(0.6, 1) * fbm(freq=6, seed=1).levels(0.2, 0.7)
plate = surface(albedo=mix("#9c9fa2", "#c4c6c8", wear) * (0.95 + 0.1 * fbm(freq=64, seed=2)),
                metallic=1, roughness=0.5 - 0.3 * wear + 0.1 * fbm(freq=32, seed=3), height=bar)
grime = colonies(density=(1 - bar) * fbm(freq=4, seed=4).levels(0.4, 0.8), size=0.02, amount=0.1,
                 edge=0.8, follow=1, texture="granular", grain=0.004, seed=5)
dirt  = surface(albedo=mix("#4a4239", "#6b6052", grime.interior), metallic=0, roughness=0.9)
material(relief=0.006, base=plate, layers=[
    layer("film", surface(albedo="#9a9184", roughness=0.7),
          mask=(1 - bar) * fbm(freq=8, seed=6).levels(0.3, 0.8)),
    layer("dirt", dirt, mask=grime.mask, height=add(thickness=0.04)),
])
