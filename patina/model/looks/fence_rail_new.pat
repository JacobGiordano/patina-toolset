# Galvanised top rail of a fence, a few years outdoors, and the pressed parts on it.
# Across: 51 cm along the rail, repeats. Down: four strips, each once round the rail (13 cm): its underside at both edges, its top in the middle. Drops hang below, so the rust sits there.
# The outer strips (0 and 3) are for the sleeve (0.05 to 0.31 across) and the cups (from 0.5 and from 0.75): water stands along their rims.
@pixel(units=100, out="much old wet rub drip")
def place(x, y):                                       # how far the rust has come, where old scales lie, where water stands, where something rubs, how much water runs here
    s = x / units                                      # 0 to 1 across
    a = y / tall                                       # 0 to 1 down
    c1 = fbm(x, y, 15, 9, 3, 5, 0.62)
    c2 = fbm(x, y, 4.5, 4, 5, 5, 0.62)
    old, wet, rub, drip = 0, 0, 0, 1
    t = fract(a * 4)                                       # once round: 0 and 1 below, 0.5 on top
    below = min(t, 1 - t)
    under = exp(0 - (below / 0.13) * (below / 0.13))
    crown = abs(t - 0.5)
    much = 0.13 + 0.60 * c1 + 0.45 * c2 + under * clamp(0.40 + 1.5 * fbm(x, y, 11, 7, 17, 4, 0.55), 0, 0.85)
    old = 0.9 * c1 + 0.8 * c2 - 0.42 + 0.5 * exp(0 - (below / 0.075) * (below / 0.075))
    if a < 0.25 or a > 0.75:                               # rims of the sleeve and the cups
        n = 0.006 * c2
        rim = max(max(exp(0 - abs(s - 0.051 + n) / 0.010), exp(0 - abs(s - 0.309 + n) / 0.010)), max(exp(0 - abs(s - 0.534 + n) / 0.008), exp(0 - abs(s - 0.608 + n) / 0.010)))
        rim = max(rim, max(exp(0 - abs(s - 0.784 + n) / 0.008), exp(0 - abs(s - 0.858 + n) / 0.010)))
        much += 0.05 + 0.60 * rim * clamp(0.75 + 1.2 * c1, 0.2, 1.2)
        old += 0.35 * rim
    drip = smoothstep(crown, 0.05, 0.25) * smoothstep(below, 0, 0.06)      # nothing runs along the crown
    wet = 0.7 * smoothstep(c2 - 0.6 * c1, 0.05, 0.5) * smoothstep(below, 0.1, 0.3)
    rub = 0.42 * exp(0 - (crown / 0.08) * (crown / 0.08)) + 0.5 * c1 + 0.4 * c2 - 0.05
    much = 0.42 * much + (-0.15)                              # a few years, not decades
    old, wet = 0, 0.6 * wet
    return much, clamp(old, 0, 1), clamp(wet, 0, 1), clamp(rub, 0, 1), clamp(drip, 0, 1)

p = place()
mm = 1 / 510                                          # one millimetre as a part of the tile
d = fine_detail(size=9 * mm, specks=0.35, pits=0.25, seed=2)                    # unrest as wide as a finger
e = fine_detail(size=2.5 * mm, specks=0.7, pits=0.6, seed=8)                    # what one sees from a hand's width
g = fine_detail(size=4 * mm, specks=0.7, pits=0.4, bumps=0.5, seed=7)    # the grains of the rust

# the zinc. Out of doors it goes chalky first here and first there: dull white-grey zinc salt beside places where the metal still shows through a thin skin
slow = fbm(freq=4, octaves=5, gain=0.55, seed=13).levels(0.32, 0.68)
ways = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2)]
@pixel(units=100, out="tone line pick")
def spangle(x, y):                                     # crystals: straight borders, each its own grey and its own fan of fine lines (whole waves, so they pass the border of the tile)
    far, who = cells(x + 0.12 * noise(x, y, 0.5, 0.5, 14), y, 1.5, 11)
    k = floor(fract(who * 7.13) * 7.99)
    q = 6.28318 * (ways[k][0] * x + ways[k][1] * y) / units
    n = noise(x, y, 6, 6, 12)
    return 0.8 * fract(who * 37.7) + 0.2 * smoothstep(far, 0, 0.5), 0.5 + 0.25 * sin(61 * q + 3 * n) + 0.16 * sin(97 * q + 5 * n) + 0.12 * sin(151 * q), fract(who * 53.9)
z = spangle()
crystal = z.tone.blur(0.25 * mm)
line = z.line
grain = fbm(freq=230, octaves=2, gain=0.7, seed=17).levels(0.25, 0.75)                                          # the grain of old zinc, about half a millimetre
dirt = (aniso_noise(scale=(60, 6), octaves=4, seed=15).levels(0.5, 0.95) * slow.smoothstep(0.35, 0.8) * p.drip * (0.5 + d.tone)).clamp(0, 1)      # dried water full of dust: here and there, not everywhere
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
big = max(pins(800, 40, 0.02, 0.24), max(pins(380, 50, 0.10, 0.20), pins(165, 60, 0.24, 0.16)))
close = big.smoothstep(-0.04, 0.10).blur(1.6 * mm)
c0 = worley(scale=1024, seed=70, bend=0.4)          # the finest, a quarter of a millimetre, stand thick, but only round the others: this is what the film is made of from close up
age0 = 1.5 * close + 0.5 * much + 0.35 * (e.tone - 0.5) - 0.24 - 0.9 * tile_random(c0.id, seed=71).value
fine = (0.24 + 0.30 * age0.clamp(0, 0.8) + 0.2 * (g.tone - 0.5) - c0.f1) * age0.smoothstep(0, 0.05) - (1 - age0.smoothstep(0, 0.05))
near = max(big, fine)                                  # above 0 inside a pin hole, growing towards its middle
pin = near.smoothstep(-0.04, 0.10)
heart = near.smoothstep(0.02, 0.42)
film = (0.8 * pin.blur(0.8 * mm) + 1.3 * pin.blur(2.5 * mm) + 0.5 * (d.tone - 0.5)).levels(0.15, 1.05)                    # what the pin holes stain between them
crust = (much + 0.38 * (pin.blur(0.35 * mm) - 0.6) + 0.55 * (g.tone - 0.5)).smoothstep(0.66, 0.92)    # closed: only where the pin holes already stand thick
# old scales on the thickest part, broken off in sheets
plates = broken_plates(size=0.02, smallest=1.5 * mm, stretch=1.3, stray=1, tilt=0.35, amount=0.8, small=0.45, patchy=0.6, ragged=0.8, worn=0.4, scars=0.4, seed=23)
scale = (p.old + 0.5 * (d.tone - 0.5) + 0.4 * (plates.height - 0.5) + 0.35 * (g.tone - 0.5)).smoothstep(0.42, 0.72) * crust
own = tile_random(plates.id, seed=26).value

ochre = palette(colors=["#93703c", "#a0804c", "#866233", "#8d6b3d"], size=4 * mm, speckle=0.5, seed=30) * (0.72 + 0.56 * g.tone)
brown = palette(colors=["#5a3625", "#69412b", "#784e30", "#462c21"], size=9 * mm, speckle=0.6, seed=31) * (0.55 + 0.9 * g.tone)
scales = palette(colors=["#4a3021", "#5b3822", "#6f4527", "#3f2b21"], size=9 * mm, speckle=0.5, seed=32) * (0.72 + 0.4 * own) * (0.6 + 0.8 * g.tone)
fresh = (0.8 * (d.tint - 0.5) + 0.6 * (e.tint - 0.5) + 0.62 * (1 - heart)).smoothstep(0.42, 0.75)                      # still young: the rims, and a spot here and there
wetrust = max(crust, 0.8 * pin * (much - 0.45).smoothstep(0, 0.2)).blur(0.5 * mm)
up = trickle(wetrust, direction='up', length=0.05, spacing=2 * mm, chance=0.7, width=3 * mm, variation=0.9, meander=1.5 * mm, taper=0.5, fade_in=0.12, falloff=0.8, halo=3.5, rough=0.9, seed=41)
dn = trickle(wetrust, direction='down', length=0.05, spacing=2 * mm, chance=0.7, width=3 * mm, variation=0.9, meander=1.5 * mm, taper=0.5, fade_in=0.12, falloff=0.8, halo=3.5, rough=0.9, seed=42)
side = fract(tiles(count=(1, 1), gap=0, bevel=0, align="edge").uv.y * 4).threshold(0.5)         # down the front and down the back; both are 0 on the crown (p.drip)
flow = mix(up.out, dn.out, 1 - side)
wash = mix(up.halo, dn.halo, 1 - side)
along = mix(up.along, dn.along, 1 - side)
run = (max(0.95 * flow, 0.9 * wash) * (0.35 + 1.0 * g.tone) * p.drip).clamp(0, 0.8)
material(relief=mm, tile="xy", tile_size=510 / 1000, base=surface(albedo=zinc, metallic=metal * (1 - 0.8 * dirt) * (1 - 0.5 * film.clamp(0, 1)) * (1 - 0.7 * pit),
        roughness=(gloss + 0.16 * (grain - 0.5) + 0.2 * dirt + 0.16 * pit).clamp(0.38, 0.95), height=0.05 * d.height + 0.035 * e.height + 0.012 * line + 0.02 * grain - 0.03 * pit), layers=[
    layer("rubbed bare", surface(albedo=mix("#86857f", "#9c9b95", d.tone), metallic=0.9, roughness=0.42 + 0.2 * (d.tone - 0.5) + 0.2 * (e.tone - 0.5)), mask=0.8 * (p.rub + 0.7 * (d.tone - 0.5) + 0.7 * (e.tone - 0.5)).smoothstep(0.45, 1.0), small=True),
    layer("white powder", surface(albedo="#a9a69b", metallic=0, roughness=0.92), mask=0.34 * powder, small=True),
    layer("runs", surface(albedo=mix("#73532f", "#8a7450", along), metallic=0, roughness=0.84), mask=run, small=True),
    layer("yellow-brown film", surface(albedo=ochre, metallic=0, roughness=0.87 + 0.08 * (g.tone - 0.5)), mask=(film * (0.25 + 1.3 * g.tone) * (0.75 + 0.5 * e.tone)).clamp(0, 0.82)),
    layer("pin holes", surface(albedo=mix(brown, mix("#92602f", ochre, 0.4), 0.8 * fresh), metallic=0, roughness=0.89 + 0.1 * (g.tone - 0.5), height=heart * (0.7 + 0.6 * g.tone)), mask=pin, height=add(thickness=0.12)),
    layer("closed crust", surface(albedo=mix(brown, "#8c5a32", 0.6 * fresh), metallic=0, roughness=0.89 + 0.12 * (g.tone - 0.5), height=0.5 + 0.35 * g.height + 0.3 * d.height), mask=crust, height=add(thickness=0.24)),
    layer("old scales", surface(albedo=mix(scales, "#4a3021", 0.4 * plates.gap), metallic=0, roughness=0.88 + 0.1 * (g.tone - 0.5) - 0.06 * own, height=plates.height + 0.06 * g.height), mask=scale, height=add(thickness=0.50)),
    layer("dust", surface(albedo="#8a7c66", metallic=0, roughness=0.95), mask=0.07 * (d.tone + e.tone).smoothstep(0.7, 1.4), small=True),
])
