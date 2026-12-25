# A wall of broken field stones in lime mortar, 2 m across. Change these first:
stones  = masonry(style="rubble", count=(5, 7), length_var=0.7, seed=3)      # any pieces: rubble, coursed, or layout polygons where the stones of a photo sit
size    = 0.07          # half the height of a stone; faces, mortar and relief all follow it
layered = 0.3           # share of split, slaty stones, the others are blocky
mortar  = 0.5           # 0.2 = raked out, deep joints, 0.8 = stones drown in it
dark, light, brown, lime = "#5f605c", "#97948a", "#86765f", "#b3ab99"

s    = stone_faces(id=stones.id, size=size, joint=0.012, layered=layered, seed=1)
j    = fill_joints(s.height, id=s.id, size=size, fill=mortar, seed=2)

own  = tile_random(s.piece, seed=3).value                                                   # every stone its own colour
rock = mix(mix(dark, light, own), brown, tile_random(s.piece, seed=4).value.smoothstep(0.7, 1)) * (0.5 + s.tone)
bed  = lime * (0.5 + j.tone)
rock = mix(rock, bed * 0.8, 0.6 * j.film)                                                   # lime left on the faces beside the joints
material(relief=size, tile_size=2, base=surface(albedo=mix(bed, rock, j.stone), roughness=mix(0.93, 0.82, j.stone), height=j.height))
