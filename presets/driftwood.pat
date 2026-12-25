# Sun-bleached driftwood and wood chips, 1 m across: litter, sticks and split wood that lie on each other, dark soil in the gaps
w    = debris(size=0.12, smallest=0.006, wide=0.08, split=0.35, chips=0.25, seed=4)
big  = fbm(freq=4, octaves=4, gain=0.6, seed=2).levels(0.34, 0.66)                  # lighter and darker parts, seen from far away
d    = fine_detail(id=w.id, size=0.02, specks=0.3, vary=0.7, seed=5)                # each piece its own blotches
wood = palette(id=w.id, colors=[(0, "#6a523d"), (0.15, "#937557"), (0.35, "#ab9b87"), (0.6, "#a3abaf"), (0.85, "#cbcfcf"), (1, "#d9dcdc")], size=0.06, pieces=0.72, seed=3)
wood = wood * (0.35 + 1.1 * w.grain) * (0.6 + 0.6 * d.tone) * (0.75 + 0.35 * big)   # fibres along each piece
wood = mix(wood, "#3a2d22", 0.8 * w.crack)
g    = fine_detail(size=0.02, specks=0.8, pits=0.05, vary=0.6, seed=6)
soil = palette(colors=["#4d4238", "#5f5348", "#372f28", "#6e6458"], size=0.05, speckle=0.7, seed=8) * (0.42 + 0.8 * g.tone)
material(relief=0.12, tile_size=1.0, base=surface(albedo=mix(soil, wood, w.cover), metallic=0, roughness=0.8 + 0.12 * d.tone, height=w.height + 0.02 * (1 - w.cover) * g.height))
