# Rolled steel bars of a walkway grating, walked on for generations.
# Across: 46 cm along the bar, repeats. Down, in millimetres: 0 to 60 the top of the wide bars, to 132 their edges and underside, 140 to 300 upright webs (upper edge at 140),
# 300 to 400 the top of the narrow bars (300 to 330) and their edges, from 400 rivet heads as discs, one every 46 mm.
@pixel(units=100, out="much old wet rub drip")
def place(x, y):                                       # how far the rust has come, where old scales lie, where water stands, where something rubs, how much water runs here
    s = x / units                                      # 0 to 1 across
    a = y / tall                                       # 0 to 1 down
    c1 = fbm(x, y, 26, 16, 3, 5, 0.62)
    c2 = fbm(x, y, 8, 6, 5, 5, 0.62)
    old, wet, rub, drip = 0, 0, 0, 1
    v = a * 460
    much = 0.34 + 0.45 * c1 + 0.45 * c2
    old = 0.9 * c1 + 0.8 * c2 - 0.45
    wet = 0.5 * smoothstep(c2 - 0.6 * c1, 0.0, 0.5)
    drip = 0
    if v < 62:                                             # the top of the wide bar: soles polish the middle, wet dirt stays at the edges
        m = abs(v - 30) / 30
        foot = 1 - smoothstep(m + 1.1 * c1 + 0.7 * c2, 0.45, 1.0)
        much += 0.16 * smoothstep(m, 0.55, 1.0) - 0.30 * foot
        old = old - 0.5 * foot
        rub = 0.62 * foot + 0.9 * c2
        wet = wet * (1 - foot)
    elif v < 138:
        much += 0.22
    elif v < 300:                                          # webs: the angle under the flange never dries
        much += 0.14 + 0.35 * exp(0 - (v - 140) / 9)
        old += 0.25 * exp(0 - (v - 140) / 12)
        drip = 0.6
    elif v < 400:                                          # the narrow bars lie a little lower: less polished
        m = abs(v - 314) / 14
        foot = (1 - smoothstep(m + 1.2 * c1 + 0.7 * c2, 0.2, 1.0)) * (1 - smoothstep(v, 326, 330))
        much += 0.10 - 0.25 * foot
        rub = 0.55 * foot + 0.5 * c2
    else:                                                  # rivets: the crown is bright, the rim holds the rust
        X = (fract(s * 10) - 0.5) * 46
        r = sqrt(X * X + (v - 430) * (v - 430))
        crown = 1 - smoothstep(r + 5 * c2, 3.5, 7.5)
        much += 0.45 * smoothstep(r + 3 * c2, 5.5, 9) - 0.35 * crown
        rub = 1.0 * crown
    return much, clamp(old, 0, 1), clamp(wet, 0, 1), clamp(rub, 0, 1), clamp(drip, 0, 1)

p = place()
mm = 1 / 460                                          # one millimetre as a part of the tile
d = fine_detail(size=9 * mm, specks=0.35, pits=0.25, seed=2)                    # unrest as wide as a finger
e = fine_detail(size=2.5 * mm, specks=0.7, pits=0.6, seed=8)                    # what one sees from a hand's width
g = fine_detail(size=3 * mm, specks=0.7, pits=0.4, bumps=0.5, seed=7)    # the grains of the rust

# the skin under the rust
slow = fbm(freq=4, octaves=5, gain=0.55, seed=13).levels(0.32, 0.68)
crystal = aniso_noise(scale=(3, 90), octaves=4, seed=12).levels(0.1, 0.9)              # rolling marks along the bar
line = aniso_noise(scale=(6, 260), octaves=2, seed=16).levels(0.1, 0.9)
grain = fbm(freq=230, octaves=2, gain=0.7, seed=17).levels(0.25, 0.75)
dirt = (aniso_noise(scale=(60, 6), octaves=4, seed=15).levels(0.5, 0.95) * slow.smoothstep(0.35, 0.8) * p.drip * (0.5 + d.tone)).clamp(0, 1)      # dried water full of dust: here and there, not everywhere
tone = 0.22 * (crystal - 0.5) + 0.10 * (line - 0.5) + 0.22 * (slow - 0.5) + 0.45 * (d.tone - 0.5) + 0.45 * (e.tone - 0.5) + 0.45 * (grain - 0.5)
zinc = mix("#2c2b2b", "#57534d", (0.5 + tone).clamp(0, 1))
metal = 0.12 + 0.10 * line
gloss = 0.58 + 0.12 * (crystal - 0.5) + 0.14 * (d.tone - 0.5) + 0.16 * (e.tone - 0.5)
zinc = mix(zinc, "#6f6250", (0.45 * dirt + 0.30 * (d.tint + e.tint - 0.75)).clamp(0, 0.6))                # and a thin skin of dust in blotches
pit = (0.6 * g.pits + 0.9 * (0.45 - g.tone) + 0.5 * (0.5 - e.tone) + 0.3 * (d.tint - 0.5)).smoothstep(0.12, 0.42)                    # eaten spots under half a millimetre, dirt in them
zinc = mix(zinc, "#5c5244", 0.55 * pit)
powder = (0.18 + p.wet * (0.3 + 0.9 * d.tone) + 0.75 * (e.tone - 0.5) + 0.45 * (d.tint - 0.5) + 0.3 * (g.tone - 0.5)).smoothstep(0.38, 0.85)

# how far the rust has come, uneven in every size
much = p.much + 0.38 * (d.tone - 0.5) + 0.46 * (e.tone - 0.5) + 0.16 * (e.tint - 0.5)
def pins(cells, seed, late, small):                    # pin holes: every cell has one; it opens when `much` passes the cell's own mark and grows from then on. Few have a low mark: lone big ones are rare
    c = worley(scale=cells, seed=seed, bend=0.6)
    age = much - late - 0.95 * tile_random(c.id, seed=seed + 1).value.pow(0.8)
    return (small + 0.95 * age + 0.44 * (g.tone - 0.5) - c.f1) * age.smoothstep(0, 0.05) - (1 - age.smoothstep(0, 0.05))
big = max(pins(640, 40, 0.02, 0.24), max(pins(300, 50, 0.10, 0.20), pins(130, 60, 0.24, 0.16)))
close = big.smoothstep(-0.04, 0.10).blur(1.6 * mm)
c0 = worley(scale=900, seed=70, bend=0.4)          # the finest, a quarter of a millimetre, stand thick, but only round the others: this is what the film is made of from close up
age0 = 1.5 * close + 0.5 * much + 0.35 * (e.tone - 0.5) - 0.24 - 0.9 * tile_random(c0.id, seed=71).value
fine = (0.24 + 0.30 * age0.clamp(0, 0.8) + 0.2 * (g.tone - 0.5) - c0.f1) * age0.smoothstep(0, 0.05) - (1 - age0.smoothstep(0, 0.05))
near = max(big, fine)                                  # above 0 inside a pin hole, growing towards its middle
pin = near.smoothstep(-0.04, 0.10)
heart = near.smoothstep(0.02, 0.42)
film = (0.8 * pin.blur(0.8 * mm) + 1.3 * pin.blur(2.5 * mm) + 0.5 * (d.tone - 0.5)).levels(0.15, 1.05)                    # what the pin holes stain between them
crust = (much + 0.38 * (pin.blur(0.35 * mm) - 0.6) + 0.55 * (g.tone - 0.5)).smoothstep(0.66, 0.92)    # closed: only where the pin holes already stand thick
# old scales on the thickest part, broken off in sheets
plates = broken_plates(size=0.022, smallest=1.5 * mm, stretch=1.3, stray=1, tilt=0.35, amount=0.8, small=0.45, patchy=0.6, ragged=0.8, worn=0.4, scars=0.4, seed=23)
scale = (p.old + 0.5 * (d.tone - 0.5) + 0.4 * (plates.height - 0.5) + 0.35 * (g.tone - 0.5)).smoothstep(0.42, 0.72) * crust
own = tile_random(plates.id, seed=26).value

ochre = palette(colors=["#6a5136", "#765e41", "#5d462d", "#665036"], size=4 * mm, speckle=0.5, seed=30) * (0.72 + 0.56 * g.tone)
brown = palette(colors=["#46302a", "#53392e", "#5f4433", "#382721"], size=8 * mm, speckle=0.6, seed=31) * (0.55 + 0.9 * g.tone)
scales = palette(colors=["#4a3021", "#5b3822", "#6f4527", "#3f2b21"], size=9 * mm, speckle=0.5, seed=32) * (0.72 + 0.4 * own) * (0.6 + 0.8 * g.tone)
fresh = (0.8 * (d.tint - 0.5) + 0.6 * (e.tint - 0.5) + 0.62 * (1 - heart)).smoothstep(0.42, 0.75)                      # still young: the rims, and a spot here and there
along = d.tint
run = 0 * d.tone
material(relief=mm, tile="x", tile_size=460 / 1000, base=surface(albedo=zinc, metallic=metal * (1 - 0.8 * dirt) * (1 - 0.5 * film.clamp(0, 1)) * (1 - 0.7 * pit),
        roughness=(gloss + 0.16 * (grain - 0.5) + 0.2 * dirt + 0.16 * pit).clamp(0.38, 0.95), height=0.05 * d.height + 0.035 * e.height + 0.012 * line + 0.02 * grain - 0.03 * pit), layers=[
    layer("rubbed bare", surface(albedo=mix("#4d463e", "#6f675c", (0.5 + 0.8 * (d.tone - 0.5) + 0.7 * (e.tone - 0.5) + 0.5 * (crystal - 0.5)).clamp(0, 1)), metallic=0.30, roughness=0.53 + 0.2 * (d.tone - 0.5) + 0.2 * (e.tone - 0.5)), mask=0.8 * (p.rub + 0.7 * (d.tone - 0.5) + 0.7 * (e.tone - 0.5)).smoothstep(0.45, 1.0), small=True),
    layer("dried mud", surface(albedo="#8c7d67", metallic=0, roughness=0.92), mask=0.62 * powder, small=True),
    layer("runs", surface(albedo=mix("#73532f", "#8a7450", along), metallic=0, roughness=0.84), mask=run, small=True),
    layer("yellow-brown film", surface(albedo=ochre, metallic=0, roughness=0.87 + 0.08 * (g.tone - 0.5)), mask=(film * (0.25 + 1.3 * g.tone) * (0.75 + 0.5 * e.tone)).clamp(0, 0.82)),
    layer("pin holes", surface(albedo=mix(brown, mix("#735232", ochre, 0.4), 0.8 * fresh), metallic=0, roughness=0.89 + 0.1 * (g.tone - 0.5), height=heart * (0.7 + 0.6 * g.tone)), mask=pin, height=add(thickness=0.12)),
    layer("closed crust", surface(albedo=mix(brown, "#6d4a30", 0.6 * fresh), metallic=0, roughness=0.89 + 0.12 * (g.tone - 0.5), height=0.5 + 0.35 * g.height + 0.3 * d.height), mask=crust, height=add(thickness=0.22)),
    layer("old scales", surface(albedo=mix(scales, "#4a3021", 0.4 * plates.gap), metallic=0, roughness=0.88 + 0.1 * (g.tone - 0.5) - 0.06 * own, height=plates.height + 0.06 * g.height), mask=scale, height=add(thickness=0.5)),
    layer("dust", surface(albedo="#8a7c66", metallic=0, roughness=0.95), mask=0.13 * (d.tone + e.tone).smoothstep(0.7, 1.4), small=True),
])
