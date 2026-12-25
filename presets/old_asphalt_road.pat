# Old asphalt road, a tile of 5 m: polished wheel tracks, weathered stones, cracks with crumbled edges, a worn yellow line. Change first:
stones, lost  = 0.0042, 0.12                      # largest stone (0.0042 = 2 cm on 5 m); share of the paint worn away (0.4 = worn through)
opened, tired = 0.0012, 1.0                       # how wide the cracks are; how many side cracks and hairlines, 0..1
line   = layout(units=100, wrap="both", edge=0, parts="box 0 4 100 10").mask                 # what is painted, in % of the tile
tracks = layout(units=100, wrap="both", edge=0, parts="box 0 24 100 42\nbox 0 66 100 84").mask   # where the wheels run
drawn  = layout(units=100, wrap="both", edge=0, parts="""                  # cracks: x y through the points, h = how wide it opens
curve -8 49 0 50.5 7 53 14 51 21 52.5 30 48 38 50 47 46 55 48.5 63 45 72 47 80 45.5 90 48 100 50.5 107 53 w=0.07 h=1
curve 38 50 41 56 39 62 43 68 41 73 w=0.07 h=0.7
curve 63 45 66 38 64 30 68 22 66 13 69 5 67 -2 w=0.07 h=0.75
curve 30 48 25 43 17 41 10 36 w=0.07 h=0.6
curve 72 90 80 93 88 90 97 94 105 92 113 95 w=0.07 h=0.8
curve 88 90 91 85 89 79 w=0.07 h=0.5
curve 22 97 29 93 36 95 44 91 w=0.07 h=0.55
""").height

cloud = fbm(freq=20, octaves=6, gain=0.65, seed=12)
clot  = fbm(freq=64, octaves=5, gain=0.8, seed=14)
raw   = 1 - (tracks.blur(0.03).warp(amount=0.03, freq=6, octaves=5, seed=11) + 0.8 * (cloud - 0.5)).clamp(0, 1)     # 1 = weathered, 0 = polished by wheels
k     = crack_open(drawn, width=opened, crumb=0.4 * stones, reach=0.07, web=tired, seed=2)
loose = (0.06 * raw + 2 * (cloud - 0.55) + 1.2 * (clot - 0.55)).clamp(0, 0.6) * (0.25 + 0.75 * raw)                # stones that have come out, in patches
a     = aggregate(size=stones, smallest=0.2 * stones, amount=1, large=0.35, proud=1, rough=0.9, expose=0.3 + 0.7 * raw, gone=max(k.gone, loose), seed=3)
pick  = (tile_random(a.id, seed=4).value + 0.9 * (cloud - 0.5) + 0.5 * (clot - 0.5)).clamp(0, 1) * (0.9 + 0.1 * raw)
stone = ramp(pick, [(0, "#30312d"), (0.2, "#4b4c46"), (0.24, "#64655d"), (0.8, "#8f9084"), (0.9, "#bdbcac"), (1, "#eeebd6")])      # few dark, many grey, few pale
stone = stone * ramp(tile_random(a.id, seed=8).value, [(0, "#ffffff"), (0.55, "#fdfff8"), (0.75, "#ffeed2"), (0.9, "#e4eef4"), (1, "#d8e6ea")])
film  = (0.28 - 0.28 * raw + 0.4 * (cloud - 0.5)).clamp(0, 1)             # rubber and bitumen still on the stones
d     = fine_detail(size=0.05, specks=0.35, pits=0.1, patchy=0.4, seed=5)
worn  = (0.66 + 0.41 * raw) * (0.52 + 1.25 * d.tone) * mix(1, (0.4 + 1.2 * clot.levels(0.25, 0.75)) * (0.5 + cloud.levels(0.2, 0.8)), 0.4 + 0.6 * raw)
road  = mix(mix("#42433c", stone, a.stone), "#56574e", film) * worn * (1 - 0.65 * a.hole)

p     = rub_off(a.height, area=line, hole=a.hole, id=a.id, amount=lost, size=0.7 * stones, patch=0.09, tops=0.8, patchy=1.1, edge=0.006, thick=0.05, seed=6)
bumps = 0.9 * raw * (clot - 0.5) + 0.5 * (cloud - 0.5) - 0.12 * (1 - k.dist.smoothstep(0, 0.012))      # not quite flat; it sags towards the cracks
dirt  = fine_detail(size=0.08, specks=0.2, pits=0.25, cracks=0.15, patchy=0.5, seed=7)
paint = mix("#e6a92a", "#a97f35", (0.25 + 0.5 * p.thin + 0.8 * (dirt.tint - 0.5)).clamp(0, 1)) * (0.55 + 0.9 * dirt.tone)
material(relief=0.0085, tile_size=5, base=surface(albedo=mix(road, paint, p.coat), metallic=0,
    roughness=mix(0.88 - 0.12 * a.stone * (1 - raw), 0.62 + 0.15 * dirt.tint, p.coat), height=p.height + bumps * (1 - 0.6 * p.coat) + mix(0.03, 0.08, p.coat) * (d.height - 0.5)))
