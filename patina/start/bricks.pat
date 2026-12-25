# A brick wall: every brick where the original has it, in its own colour, chipped, folded and fired unevenly, in sandy mortar that sags between them.
# for:     brick walls, chimneys, brick floors, clinker, block walls: units in straight courses
# measure: --rows light
# change:  joints darker than the bricks: measure with --rows dark. A ledge, sill or window in the picture: --without x0,y0,x1,y1 leaves it out
# change:  chips (nicks and knocked-off corners), spalled (share of bricks that lost their skin), cracks (folds), worn (0.4 = a century of weather)
# change:  mortar (0.3 = raked out, 0.7 = nearly flush), joint (wider joints), lime (mortar left on the bricks), soot (dirt in the hollows)
use("bricks.measured.pat")

proud   = 0.45
chips   = 0.5
spalled = 0.25
cracks  = 0.5
worn    = 0
mortar  = 0.5
joint   = 0.09
lime    = 0.5
soot    = 0.1
level   = rgb(1, 1, 1)  # brightness and tint of the whole: patina start sets it from the original
size    = m_piece_size                                                 # height of a brick; faces, mortar, grain and relief all follow it

b = brick_faces(id=m_pieces.id, size=size, proud=proud, chips=chips, spalled=spalled, cracks=cracks, worn=worn, joint=joint * size, seed=1)
j = fill_joints(b.height, id=b.id, size=size, fill=mortar, sag=0.5, smear=0.5, shrunk=0.4, sandy=0.5, grain=0.05 * size, film=lime, seed=2)
fired = fine_detail(id=b.piece, size=0.6 * size, specks=0.45, pits=0.12, cracks=0.1, bumps=0.3, vary=0.7, seed=5)      # clouds, blisters and grains of each brick
sand  = fine_detail(size=0.25 * size, specks=0.35, pits=0.1, cracks=0.03, seed=6)
grain = fine_detail(size=0.08 * size, specks=0.9, pits=0.25, cracks=0, patchy=0.3, seed=7)

# colours of the original: each brick, and the mortar beside it (red with brick dust where the original hides the joints)
clay  = mix(m_piece_color, m_pieces.color, 0.75 * m_pieces.mask)
fire  = palette(id=b.piece, colors=[(0, "#e6dad6"), (0.3, "#fdf0e8"), (0.52, "#f2e6e4"), (0.72, "#cbbdba"), (0.84, "#ffefdc"), (0.94, "#a0918f")], size=0.6 * size, pieces=0.72, speckle=0.45, seed=9)
skin  = clay * fire * rgb(1.08, 1.2, 1.27) * (0.5 + b.tone) * (0.5 + fired.tone) * (0.75 + 0.5 * grain.tone)
fresh = clay * "#ffd9c0" * 1.3 * (0.5 + b.tone) * (0.45 + 1.1 * fired.tone)                    # clay the weather has not reached yet
shows = abs(grayscale(m_joint_color) - grayscale(m_piece_color)).smoothstep(0.02, 0.08)          # 0 where the original hides the joints
lines = (m_joint_color + 0.5 * shows * (m_joint_color - m_piece_color)).clamp(0.01, 0.9)       # a small picture blurs thin joints into the bricks: taken back
bed   = lines * 1.15 * (0.5 + j.tone) * (0.55 + 0.9 * grain.tone) * (0.55 + 0.9 * sand.tone)
left  = (j.film + 0.35 * (fired.tint - 0.5) - 0.9 * (b.tone - 0.5) - b.holes).smoothstep(0.34, 0.5)      # lime stays in the shallow hollows
wall  = mix(bed, mix(mix(skin, fresh, 0.55 * b.chip), bed, 0.75 * left), j.stone) * level

high  = j.height + mix(0.01 * (grain.height - 0.5), 0.005 * (fired.height - 0.5) + 0.003 * (grain.height - 0.5), j.stone)
cloud = fbm(freq=6, octaves=6, gain=0.65, seed=31)
dirt  = mix("#8a7f76", "#c4bcb2", cloud.levels(0.3, 0.7)) * (0.6 + 0.8 * grain.tone)      # multiplied: what is under it shows through
material(relief=size, tile_size=2, base=surface(albedo=wall, metallic=0, roughness=mix(0.93, 0.86 + 0.08 * fired.tint, j.stone), height=high), layers=[
    layer("firing spots", surface(albedo=clay * level * 0.35, roughness=0.8), mask=fired.bumps * j.stone * 0.6, height=keep(), small=True),
    layer("pale grains", surface(albedo=clay * level * "#ffeedd" * 1.7, roughness=0.85), mask=fired.specks * j.stone * 0.45, height=keep(), small=True),
    layer("holes", surface(albedo=clay * level * 0.28, roughness=0.92), mask=max(0.6 * b.holes, 0.5 * max(fired.pits, fired.cracks)) * j.stone, height=keep(), small=True),
    layer("soot", surface(albedo=dirt, roughness=0.95, metallic=0, height=0.3 * (cloud - 0.5) + 0.04 * grain.tone), blend_albedo="multiply", mask=(0.4 + cloud).clamp(0, 1), height=height_max(covers=0.7 * soot, softness=0.2), small=True),
])
