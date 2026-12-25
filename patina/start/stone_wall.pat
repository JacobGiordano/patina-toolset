# A wall or floor of broken stones in mortar: every stone where the original has it, in its own colour, with a broken face that juts out.
# for:     stone walls, field stones, rubble, setts, slate, broken paving: stones with visible joints
# measure: --pieces light
# change:  joints darker than the stones: measure with --pieces dark; wrong outlines: --seeds with one point in each stone
# change:  mortar (0.2 = deep, raked out joints, 0.8 = the stones drown in it), layered (share of split, slaty stones), proud (how far they stand out)
# change:  broken (how rough the faces are), lime (mortar left on the stones), soot (dirt in the hollows)
use("stone_wall.measured.pat")

mortar  = 0.5
layered = 0.3
proud   = 0.65
broken  = 0.5
lime    = 0.6
soot    = 0.1
level   = rgb(1, 1, 1)  # brightness and tint of the whole: patina start sets it from the original
size    = 0.5 * m_piece_size                                           # half as high as a stone; faces, mortar and relief all follow it

s = stone_faces(id=m_pieces.id, size=size, layered=layered, proud=proud, broken=broken, ragged=0.7, seed=1)
j = fill_joints(s.height, id=s.id, size=size, fill=mortar, seed=2)

# colours of the original: each stone and the mortar beside it, with the light and dark of the broken faces
cloud = fbm(freq=6, octaves=6, gain=0.65, seed=5)
own   = tile_random(s.piece, seed=3).value                             # no two stones, and no two faces of one stone, quite alike
rock  = mix(m_piece_color, m_pieces.color, 0.5 * m_pieces.mask) * (0.5 + s.tone).pow(1.6) * (0.95 + 0.25 * own + 0.3 * (cloud - 0.5))
bed   = m_joint_color * (0.5 + j.tone).pow(1.5) * (0.9 + 0.3 * cloud)
rock  = mix(rock, bed * 0.85, lime * j.film)
wall  = mix(bed, rock, j.stone) * level

# soot and dust: a layer of its own that settles by height, deepest where the wall is lowest
grit  = fine_detail(size=0.004, specks=0.6, pits=0.4, vary=0.8, seed=81)
dirt  = mix("#8d867c", "#c9c5bd", cloud.levels(0.3, 0.7)) * (0.6 + 0.8 * grit.tone)      # multiplied: what is under it shows through
material(relief=size, tile_size=2, base=surface(albedo=wall, metallic=0, roughness=mix(0.93, 0.82, j.stone) + 0.06 * (grit.tone - 0.5), height=j.height), layers=[
    layer("soot", surface(albedo=dirt, roughness=0.95, metallic=0, height=0.3 * (cloud - 0.5) + 0.04 * grit.tone), blend_albedo="multiply", mask=(0.4 + cloud).clamp(0, 1), height=height_max(covers=0.7 * soot, softness=0.2), small=True),
])
