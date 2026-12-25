# An old brick wall, 2 m across: bricks from several firings in sagging lime mortar, some half bricks, a few smeared over; soot, lime bloom
plan  = ashlar(count=(8, 20), course_var=0.06, length_var=0.45, row_offset=0.42, seed=3)
m     = masonry(id=plan.id, count=(8, 20), wear=0.45, mortar=0.69, uneven=0.6, gap=0.0115, rounding=0.004, height_var=0.25, seed=3)
b     = fine_detail(id=m.id, size=0.03, specks=0.4, pits=0.05, cracks=0.3, bumps=0.45, vary=0.8, seed=5)  # every brick its own
s     = fine_detail(size=0.012, specks=0.25, pits=0.05, cracks=0.05, seed=6)                   # the mortar's sand
bow   = aniso_noise(scale=(8, 40), octaves=4, seed=17) - 0.5 - 1.2 * fbm(freq=16, octaves=4, seed=18).smoothstep(0.62, 0.8)        # drawn lengthwise when wet, a few dents
wall  = m.height + mix(0.035 * (b.height - 0.75) + 0.05 * bow, 0.030 * (s.height - 0.75), m.gap)
w     = weather(wall, id=m.id, amount=0.35, wear=0.35, scale=0.01, run_length=0.25, seed=4)
clay  = palette(id=m.id, colors=[(0, "#7f574c"), (0.3, "#8f685d"), (0.5, "#a4745f"), (0.68, "#a58a7b"), (0.85, "#6d5a56")], size=0.035, pieces=0.75, speckle=0.2, seed=9)
clay  = mix(clay, "#b3a08e", m.damage * 0.35) * (0.95 + 0.15 * distance(m.gap).smoothstep(0, 0.006))     # fresh breaks are paler, the rim is dirty
sag   = distance(m.gap, target="off").smoothstep(0, 0.009)                                               # 0 beside the brick, where the dirt sits, 1 in the middle of the joint
lime  = palette(colors=[(0, "#76726d"), (0.5, "#7d7973"), (0.85, "#706d69")], size=0.05, speckle=0.2, seed=12) * (0.84 + 0.17 * sag) * (1.42 - 0.84 * s.tone)
bloom = fbm(freq=5, octaves=8, gain=0.62, seed=21).smoothstep(0.56, 0.72)
material(relief=0.0185, tile_size=2, base=surface(albedo=clay * (0.55 + 1.05 * b.tone), roughness=0.77 + 0.11 * b.tone, height=wall), layers=[
    layer("lumps", surface(albedo="#544c48", roughness=0.88), mask=b.bumps * 0.8, small=True),
    layer("lime film", surface(albedo=lime * 0.85, roughness=0.86), mask=m.film * (0.25 + 0.6 * b.tint)),
    layer("lime bloom", surface(albedo="#aeaaa3", roughness=0.88), mask=bloom * (0.2 + 0.7 * b.tint) * 0.3),
    layer("mortar", surface(albedo=lime, roughness=0.87), mask=m.gap),
    layer("holes", surface(albedo="#4a403a", roughness=0.9), mask=max(m.pits, max(b.pits, b.cracks)) * (1 - m.gap) * 0.55, small=True),
    layer("soot", surface(albedo="#3d3733", roughness=0.88), mask=w.grime * 0.32),
])
