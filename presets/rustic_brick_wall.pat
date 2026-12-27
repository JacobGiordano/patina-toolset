# A rustic brick wall, 2 m across: drag-faced buff bricks with torn skin, smoky middles and spots of melted iron; the joints lie back, green damp in places
rows = 20                                        # courses; the relief follows
b    = bricks(count=(7, rows), joint=0.007, variety=0.6, chips=0.3, torn=0.85, pits=0.1, spots=0.7, recess=0.55, hollow=0.4, smear=0, aged=0.2, seed=2)
own  = tile_random(b.piece, seed=2)              # a number for each brick: most are alike, the first and last few are not
clay = ramp(own, [(0, "#48352b"), (0.03, "#543d2f"), (0.045, "#704630"), (0.4, "#80553a"), (0.75, "#7f5d3c"), (0.95, "#8a6a42"), (0.965, "#93754c"), (1, "#987b52")])
clay = mix(mix(clay, "#8c5434", 0.6 * tile_random(b.piece, seed=5) * b.band), "#5a5048", 0.85 * b.core)
clay = clay * 4 * mix("#a6a8ad", "#d0cbc2", b.mottle) * mix("#a9a7a5", "#cbcac8", b.speck)
clay = mix(mix(clay, "#33272a", 0.85 * b.spots), "#99704c", 0.5 * b.chip) * (0.5 + b.tone)
lime = "#6b6157" * (0.5 + b.tone)
wall = mix(lime, mix(clay, lime, 0.12 * b.film), b.brick)
damp = fbm(freq=2, octaves=9, gain=0.6, seed=8).levels(0.45, 0.8)                           # the weather does not know where a brick ends
wall = wall * mix("#ffffff", "#a9ab98", damp)
material(relief=1 / rows, tile_size=2, base=surface(albedo=wall, metallic=0, roughness=mix(0.93, 0.9, b.brick) - 0.06 * damp, height=b.height))
