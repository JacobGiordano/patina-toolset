# An old brick wall, 2 m across: salvaged bricks from many houses in thick smeared mortar, some burnt black, some without their skin; soot and lime bloom
rows = 20                                        # courses; the relief follows
b    = bricks(count=(7, rows), joint=0.012, variety=1, chips=0.45, creased=0.2, pits=0.35, spalled=0.08, worn=0.12, recess=0.1, hollow=0.2, smear=0.3, aged=0.5, seed=7)
own  = tile_random(b.piece, seed=2)              # a number for each brick: most are red, the first and last few are not
clay = ramp(own, [(0, "#302c2c"), (0.05, "#3f3633"), (0.07, "#5d4a42"), (0.35, "#84503f"), (0.6, "#9c5a44"), (0.8, "#a8664a"), (0.92, "#b07c52"), (0.94, "#a68c72"), (1, "#ae987e")])
clay = mix(clay, "#7b5a50", 0.6 * tile_random(b.piece, seed=5))
clay = mix(mix(clay, "#5e5650", 0.8 * b.core), "#b59a74", 0.7 * b.band * tile_random(b.piece, seed=5))      # smoke in the middle, pale stripes from the kiln
clay = clay * 4 * mix("#a6a8aa", "#d0cac4", b.mottle) * mix("#a9a7a5", "#cbcac8", b.speck)
clay = mix(mix(clay, "#352d2b", 0.75 * b.spots), "#9c6450", 0.6 * b.chip) * (0.5 + b.tone)
lime = "#6f6a65" * (0.5 + b.tone)
wall = mix(lime, mix(clay, lime, 0.7 * b.film), b.brick)
soot  = fbm(freq=3, octaves=9, gain=0.62, seed=21).levels(0.40, 0.75)                       # the weather does not know where a brick ends
bloom = fbm(freq=5, octaves=9, gain=0.65, seed=33).smoothstep(0.58, 0.74) * (0.35 + 0.65 * b.speck)
wall = mix(wall * mix("#ffffff", "#9a948f", soot), "#aeaaa3", 0.32 * bloom)
material(relief=1 / rows, tile_size=2, base=surface(albedo=wall, metallic=0, roughness=mix(0.9, 0.83, b.brick) + 0.05 * bloom, height=b.height))
