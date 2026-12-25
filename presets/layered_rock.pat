# Weathered layered rock, 2 m across: tilted plates that break off in long ledges, silt on the ledges, coarse grain
f     = broken_plates(size=0.3, smallest=0.007, stretch=4, amount=1, small=0.35, patchy=0.9, worn=0.55, scars=0.35, seed=4)
swell = fbm(freq=2, octaves=6, gain=0.5, seed=5)                                                       # the face bulges and sinks
d     = fine_detail(size=0.006, specks=0.9, pits=0.08, cracks=0.12, patchy=0.6, seed=6)
big   = tile_random(worley(scale=350, seed=12).id).value                                               # crystals 6 mm across, and finer ones between them
fine  = tile_random(worley(scale=512, seed=13).id).value
c     = 0.15 * big + 0.45 * fine + 0.40 * value_noise(freq=512, seed=14)
h     = f.height + 0.5 * swell + 0.010 * d.height + 0.006 * c
brown = palette(colors=["#9b7c67", "#8c7562", "#a38771", "#846855"], size=0.18, speckle=0.4, seed=7)
bare  = (fbm(freq=4, octaves=7, gain=0.6, seed=8) + 0.12 * f.lip + 0.10 * f.scar).smoothstep(0.54, 0.66)     # where the skin came off: paler, greyer
rust  = fbm(freq=5, octaves=6, gain=0.6, seed=9).smoothstep(0.62, 0.74)
spots = colonies(size=0.025, amount=0.05, edge=0.5, seed=10)
stone = mix(mix(brown, "#a8998a", bare * 0.7), "#a5653a", rust * 0.7)
stone = mix(stone, "#b5744f", fine.smoothstep(0.7, 0.95) * 0.3) * (0.9 * d.tone + 1.7 * c - 0.32)         # reddish crystals among the grey
stone = mix(stone, "#4a4541", max(max(f.gap, d.pits * 0.7), c.smoothstep(0.30, 0.18) * 0.85))
floor = (h - h.blur(0.03)).levels(-0.02, 0.10)
silt  = ((1 - floor) * fbm(freq=3, octaves=5, seed=11).smoothstep(0.42, 0.62) + 0.5 * (c - 0.5)).smoothstep(0.6, 0.85)
material(relief=0.07, tile_size=2.0, base=surface(albedo=stone, roughness=0.80 + 0.08 * c + 0.06 * d.tone, height=h), layers=[
    layer("spots", surface(albedo="#5f5b58", roughness=0.8), mask=spots * 0.7),
    layer("silt", surface(albedo="#70645a", roughness=0.92), mask=silt * 0.75),
])
