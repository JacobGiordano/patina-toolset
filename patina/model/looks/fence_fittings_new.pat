# Galvanised fittings of a fence, each kind on a strip of its own, rusted where that part rusts.
# 20 cm across, repeats. Down, four strips of 5 cm: 0 and 3 lying bands (outer face, edge, inner face, edge; bolt holes at 0.088 and 0.912), 1 the standing bar (up is to the right; a wire touches it every 5 cm),
# 2 bolts, twice side by side: two domed heads as discs round 13 mm, washer from 28 mm, nut from 37, end of the thread from 50, cut ends of the bars from 62 on.
@pixel(units=100, out="much old wet rub drip")
def place(x, y):                                       # how far the rust has come, where old scales lie, where water stands, where something rubs, how much water runs here
    s = x / units                                      # 0 to 1 across
    a = y / tall                                       # 0 to 1 down
    c1 = fbm(x, y, 18, 14, 3, 5, 0.62)
    c2 = fbm(x, y, 6, 5, 5, 5, 0.62)
    old, wet, rub, drip = 0, 0, 0, 1
    X = s * 200                                            # millimetres along the strip and across it
    v = fract(a * 4) * 50
    much = 0.24 + 0.52 * c1 + 0.42 * c2
    old = 0.9 * c1 + 0.8 * c2 - 0.55
    drip = 0
    if a > 0.25 and a < 0.5:                               # the bar: its cut edges, where the wires touch, and streaks that run down from there
        w = fract(0 - X / 50) * 50                        # how far below a wire
        touch = max(exp(0 - w * w / 30), exp(0 - (50 - w) * (50 - w) / 30))
        edge = max(exp(0 - pow(abs((v - 19.8) / 2.6), 2)), max(exp(0 - pow(abs((v - 42.5) / 2.6), 2)), exp(0 - pow(abs((v + 7.5) / 2.6), 2))))
        streak = smoothstep(fbm(x, y, 26, 1.5, 9, 4, 0.55), 0.0, 0.5)
        much += 0.38 * touch * (0.7 + 0.9 * c2) + 0.36 * edge * (0.7 + 0.9 * c1) + 0.36 * streak * (0.3 + 0.9 * exp(0 - w / 16)) - 0.04
        old += 0.35 * edge + 0.35 * touch
        drip = 1
    elif a >= 0.5 and a < 0.75:                            # bolts: rims, corners and the cut thread first
        b = fract(s * 2) * 100
        if b < 26:
            r = min(abs(v - 12.5), abs(v - 37.5))
            r = sqrt((b - 13) * (b - 13) + r * r)
            much += 0.12 + 0.62 * smoothstep(r + 3.0 * c2, 5.5, 11.0)
            old += 0.35 * smoothstep(r, 8, 11.5)
        else:
            b += 0.8 * c2
            rim = max(exp(0 - pow(abs((b - 29) / 1.8), 2)), max(exp(0 - pow(abs((b - 37.4) / 1.7), 2)), exp(0 - pow(abs((b - 43.3) / 1.6), 2))))
            much += 0.10 + 0.50 * rim + 0.75 * smoothstep(b, 47, 49)
            old += 0.35 * rim + 0.4 * smoothstep(b, 47, 49)
    else:                                                  # bands: cut edges, the lower one most, a ring where the washer sits, the ends
        top = exp(0 - pow(abs((v - 21.5) / 2.4), 2))
        low = max(exp(0 - pow(abs((v - 44.8) / 3.2), 2)), exp(0 - pow(abs((v + 5.2) / 3.2), 2)))
        side = min(abs(X - 17.6), abs(X - 182.4))
        far = sqrt(side * side + (v - 9.9) * (v - 9.9))
        ring = exp(0 - pow(abs((far - 9.4 + 1.5 * c2) / 2.6), 2))
        much += 0.40 * top * (0.75 + 0.9 * c1) + 0.58 * low * (0.8 + 0.7 * c1) + 0.40 * ring * (0.8 + 0.8 * c2) + 0.35 * exp(0 - min(X, 200 - X) / 5)
        old += 0.25 * top + 0.5 * low + 0.2 * ring
    wet = 0.7 * smoothstep(c2 - 0.6 * c1, 0.05, 0.5)
    rub = 0.7 * c1 - 0.6 * c2 - 0.1
    much = 0.42 * much + (-0.13)                              # a few years, not decades
    old, wet = 0, 0.6 * wet
    return much, clamp(old, 0, 1), clamp(wet, 0, 1), clamp(rub, 0, 1), clamp(drip, 0, 1)

p = place()
mm = 1 / 200                                          # one millimetre as a part of the tile
d = fine_detail(size=9 * mm, specks=0.35, pits=0.25, seed=2)                    # unrest as wide as a finger
e = fine_detail(size=2.5 * mm, specks=0.7, pits=0.6, seed=8)                    # what one sees from a hand's width
g = fine_detail(size=3 * mm, specks=0.7, pits=0.4, bumps=0.5, seed=7)    # the grains of the rust

# the zinc. Out of doors it goes chalky first here and first there: dull white-grey zinc salt beside places where the metal still shows through a thin skin
slow = fbm(freq=4, octaves=5, gain=0.55, seed=13).levels(0.32, 0.68)
ways = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2)]
@pixel(units=100, out="tone line pick")
def spangle(x, y):                                     # crystals: straight borders, each its own grey and its own fan of fine lines (whole waves, so they pass the border of the tile)
    far, who = cells(x + 0.12 * noise(x, y, 0.5, 0.5, 14), y, 3.6, 11)
    k = floor(fract(who * 7.13) * 7.99)
    q = 6.28318 * (ways[k][0] * x + ways[k][1] * y) / units
    n = noise(x, y, 6, 6, 12)
    return 0.8 * fract(who * 37.7) + 0.2 * smoothstep(far, 0, 0.5), 0.5 + 0.25 * sin(61 * q + 3 * n) + 0.16 * sin(97 * q + 5 * n) + 0.12 * sin(151 * q), fract(who * 53.9)
z = spangle()
crystal = z.tone.blur(0.25 * mm)
line = z.line
grain = fbm(freq=150, octaves=2, gain=0.7, seed=17).levels(0.25, 0.75)                                          # the grain of old zinc, about half a millimetre
dirt = (aniso_noise(scale=(8, 40), octaves=4, seed=15).levels(0.5, 0.95) * slow.smoothstep(0.35, 0.8) * p.drip * (0.5 + d.tone)).clamp(0, 1)      # dried water full of dust: here and there, not everywhere
share = z.pick - 0.5                                    # every crystal its own mixture of chalk and bare metal
tone = 0.20 * (crystal - 0.5) + 0.14 * (line - 0.5) + 0.14 * (slow - 0.5) + 0.40 * (d.tone - 0.5) + 0.50 * (e.tone - 0.5) + 0.75 * (grain - 0.5)
zinc = mix("#74767a", "#b3b6b8", (0.5 + tone + 0.12 * share).clamp(0, 1))
metal = 0.60 + 0.42 * share
gloss = 0.45 - 0.16 * share + 0.08 * (crystal - 0.5) + 0.05 * line + 0.12 * (d.tone - 0.5) + 0.12 * (e.tone - 0.5)
zinc = mix(zinc, "#6f6250", (0.22 * dirt + 0.16 * (d.tint + e.tint - 0.75)).clamp(0, 0.6))                # and a thin skin of dust in blotches
pit = (0.6 * g.pits + 0.9 * (0.45 - g.tone) + 0.5 * (0.5 - e.tone) + 0.3 * (d.tint - 0.5)).smoothstep(0.12, 0.42)                    # eaten spots under half a millimetre, dirt in them
zinc = mix(zinc, "#5c5244", 0.30 * pit)
powder = (0.18 + p.wet * (0.3 + 0.9 * d.tone) + 0.75 * (e.tone - 0.5) + 0.45 * (d.tint - 0.5) + 0.3 * (g.tone - 0.5)).smoothstep(0.38, 0.85)

# how far the rust has come, uneven in every size
much = p.much + 0.20 * (d.tone - 0.5) + 0.22 * (e.tone - 0.5) + 0.10 * (e.tint - 0.5)
def pins(cells, seed, late, small):                    # pin holes: every cell has one; it opens when `much` passes the cell's own mark and grows from then on. Few have a low mark: lone big ones are rare
    c = worley(scale=cells, seed=seed, bend=0.6)
    age = much - late - 0.95 * tile_random(c.id, seed=seed + 1).value.pow(0.8)
    return (small + 0.95 * age + 0.44 * (g.tone - 0.5) - c.f1) * age.smoothstep(0, 0.05) - (1 - age.smoothstep(0, 0.05))
big = max(pins(360, 40, 0.02, 0.24), max(pins(165, 50, 0.10, 0.20), pins(70, 60, 0.24, 0.16)))
close = big.smoothstep(-0.04, 0.10).blur(1.6 * mm)
c0 = worley(scale=500, seed=70, bend=0.4)          # the finest, a quarter of a millimetre, stand thick, but only round the others: this is what the film is made of from close up
age0 = 1.5 * close + 0.5 * much + 0.35 * (e.tone - 0.5) - 0.24 - 0.9 * tile_random(c0.id, seed=71).value
fine = (0.24 + 0.30 * age0.clamp(0, 0.8) + 0.2 * (g.tone - 0.5) - c0.f1) * age0.smoothstep(0, 0.05) - (1 - age0.smoothstep(0, 0.05))
near = max(big, fine)                                  # above 0 inside a pin hole, growing towards its middle
pin = near.smoothstep(-0.04, 0.10)
heart = near.smoothstep(0.02, 0.42)
film = (0.8 * pin.blur(0.8 * mm) + 1.3 * pin.blur(2.5 * mm) + 0.5 * (d.tone - 0.5)).levels(0.15, 1.05)                    # what the pin holes stain between them
crust = (much + 0.38 * (pin.blur(0.35 * mm) - 0.6) + 0.55 * (g.tone - 0.5)).smoothstep(0.66, 0.92)    # closed: only where the pin holes already stand thick
# old scales on the thickest part, broken off in sheets
plates = broken_plates(size=0.035, smallest=1.5 * mm, stretch=1.3, stray=1, tilt=0.35, amount=0.8, small=0.45, patchy=0.6, ragged=0.8, worn=0.4, scars=0.4, seed=23)
scale = (p.old + 0.5 * (d.tone - 0.5) + 0.4 * (plates.height - 0.5) + 0.35 * (g.tone - 0.5)).smoothstep(0.42, 0.72) * crust
own = tile_random(plates.id, seed=26).value

ochre = palette(colors=["#93703c", "#a0804c", "#866233", "#8d6b3d"], size=4 * mm, speckle=0.5, seed=30) * (0.72 + 0.56 * g.tone)
brown = palette(colors=["#5a3625", "#69412b", "#784e30", "#462c21"], size=7 * mm, speckle=0.6, seed=31) * (0.55 + 0.9 * g.tone)
scales = palette(colors=["#4a3021", "#5b3822", "#6f4527", "#3f2b21"], size=9 * mm, speckle=0.5, seed=32) * (0.72 + 0.4 * own) * (0.6 + 0.8 * g.tone)
fresh = (0.8 * (d.tint - 0.5) + 0.6 * (e.tint - 0.5) + 0.62 * (1 - heart)).smoothstep(0.42, 0.75)                      # still young: the rims, and a spot here and there
wetrust = max(crust, 0.8 * pin * (much - 0.45).smoothstep(0, 0.2)).blur(0.5 * mm)
flow = trickle(wetrust, direction='left', length=0.16, spacing=2 * mm, chance=0.7, width=3 * mm, variation=0.9, meander=1.5 * mm, taper=0.5, fade_in=0.12, falloff=0.8, halo=3.5, rough=0.9, seed=41)
wash = flow.halo
along = flow.along
flow = flow.out
run = (max(0.95 * flow, 0.9 * wash) * (0.35 + 1.0 * g.tone) * p.drip).clamp(0, 0.8)
material(relief=mm, tile="xy", tile_size=200 / 1000, base=surface(albedo=zinc, metallic=metal * (1 - 0.8 * dirt) * (1 - 0.5 * film.clamp(0, 1)) * (1 - 0.7 * pit),
        roughness=(gloss + 0.16 * (grain - 0.5) + 0.2 * dirt + 0.16 * pit).clamp(0.38, 0.95), height=0.05 * d.height + 0.035 * e.height + 0.012 * line + 0.02 * grain - 0.03 * pit), layers=[
    layer("rubbed bare", surface(albedo=mix("#86857f", "#9c9b95", d.tone), metallic=0.9, roughness=0.42 + 0.2 * (d.tone - 0.5) + 0.2 * (e.tone - 0.5)), mask=0.8 * (p.rub + 0.7 * (d.tone - 0.5) + 0.7 * (e.tone - 0.5)).smoothstep(0.45, 1.0), small=True),
    layer("white powder", surface(albedo="#a9a69b", metallic=0, roughness=0.92), mask=0.34 * powder, small=True),
    layer("runs", surface(albedo=mix("#73532f", "#8a7450", along), metallic=0, roughness=0.84), mask=run, small=True),
    layer("yellow-brown film", surface(albedo=ochre, metallic=0, roughness=0.87 + 0.08 * (g.tone - 0.5)), mask=(film * (0.25 + 1.3 * g.tone) * (0.75 + 0.5 * e.tone)).clamp(0, 0.82)),
    layer("pin holes", surface(albedo=mix(brown, mix("#92602f", ochre, 0.4), 0.8 * fresh), metallic=0, roughness=0.89 + 0.1 * (g.tone - 0.5), height=heart * (0.7 + 0.6 * g.tone)), mask=pin, height=add(thickness=0.11)),
    layer("closed crust", surface(albedo=mix(brown, "#8c5a32", 0.6 * fresh), metallic=0, roughness=0.89 + 0.12 * (g.tone - 0.5), height=0.5 + 0.35 * g.height + 0.3 * d.height), mask=crust, height=add(thickness=0.20)),
    layer("old scales", surface(albedo=mix(scales, "#4a3021", 0.4 * plates.gap), metallic=0, roughness=0.88 + 0.1 * (g.tone - 0.5) - 0.06 * own, height=plates.height + 0.06 * g.height), mask=scale, height=add(thickness=0.40)),
    layer("dust", surface(albedo="#8a7c66", metallic=0, roughness=0.95), mask=0.07 * (d.tone + e.tone).smoothstep(0.7, 1.4), small=True),
])
