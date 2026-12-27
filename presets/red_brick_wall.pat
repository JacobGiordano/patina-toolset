# A clean red brick wall, 2 m across: factory bricks of two firings, one in twenty overburnt or pale, some sooty weather over all of them
rows = 28                                        # courses; the relief follows
b    = bricks(count=(8, rows), joint=0.0055, variety=0.5, chips=0.25, pits=0.2, recess=0.2, hollow=0.35, smear=0.05, aged=0.2, seed=4)
own  = tile_random(b.piece, seed=2)              # a number for each brick: most are alike, the first and last few are not
clay = ramp(own, [(0, "#4a322d"), (0.03, "#54372f"), (0.045, "#743f32"), (0.4, "#85493a"), (0.8, "#935643"), (0.94, "#9d6852"), (0.965, "#a47a62"), (1, "#a9836a")])
clay = mix(clay, "#83604f", 0.45 * tile_random(b.piece, seed=5))
clay = mix(mix(clay, "#5e4a42", 0.6 * b.core), "#a5745c", 0.35 * b.band)                    # smoke in the middle, pale stripes where bricks lay across in the kiln
clay = clay * 4 * mix("#a8a9ac", "#cec9c4", b.mottle) * mix("#a9a7a5", "#cbcac8", b.speck)
clay = mix(mix(clay, "#3a2c28", 0.5 * b.spots), "#b87d62", 0.5 * b.chip) * (0.5 + b.tone)
lime = "#b5a193" * (0.5 + b.tone)
wall = mix(lime, mix(clay, lime, 0.35 * b.film), b.brick)
soot = fbm(freq=3, octaves=9, gain=0.62, seed=21).levels(0.42, 0.78)                        # the weather does not know where a brick ends
wall = wall * mix("#ffffff", "#b9b2ac", soot)
material(relief=1 / rows, tile_size=2, base=surface(albedo=wall, metallic=0, roughness=mix(0.9, 0.8, b.brick) + 0.05 * soot, height=b.height))
