# A brick wall: every brick where the original has it, in its own colours, no two alike, with the mortar between, on and around them.
# for:     brick walls, chimneys, clinker, block walls: units in straight courses, new or old, clean or daubed with mortar
# measure: --rows bricks
# change:  variety (how much one brick differs from the next), chips, worn (0.4 = a century of weather), aged (mortar washed out)
# change:  what they are: torn (rustic, drag-faced), creased (hand-moulded), pits, spalled (share that lost their skin to frost)
# change:  recess (how far the mortar lies back, cm: 0 = flush, 1 = raked out), hollow (struck with a tool), smear and film (mortar on the bricks)
# change:  a window, sill or sign in the picture: --without x0,y0,x1,y1 leaves it out. Bricks found wrong: --rows bricks,light or bricks,dark
use("bricks.measured.pat")

variety = 0.7
chips   = 0.25
torn    = 0
creased = 0
pits    = 0.15
spalled = 0
worn    = 0.05
recess  = 0.25
hollow  = 0.2
aged    = 0.3
smear   = min(1.5 * m_smeared, 0.9)                  # from here three amounts the original gives; write numbers to change them
film    = min(0.1 + 1.2 * m_smeared, 0.5)
spots   = min(max(75 * m_burnt_share - 0.35, 0), 1)
level   = rgb(1, 1, 1)  # brightness and tint of the whole: patina start sets it from the original
size    = m_course                                   # height of a course; faces, mortar, sand and relief all follow it

b = bricks(id=m_pieces.id, size=size, joint=0, variety=variety, chips=chips, torn=torn, creased=creased, pits=pits, spots=spots, spalled=spalled,
           worn=worn, recess=recess, hollow=hollow, smear=smear, aged=aged, seed=3)

# the colours of the original, place by place, their borders made ragged; what is finer than that is made anew, as strong as it was measured
clouds = fbm(freq=round(2 / size), octaves=6, gain=0.65, seed=4).levels(0.3, 0.7)
clay = mix(warp(m_piece_color, amount=0.16 * size, freq=min(round(2.4 / size), 64), octaves=6, seed=5), m_pieces.color, 0.12 * m_pieces.mask)
clay = clay * mix(m_patch[0], m_patch[1], b.mottle) * mix(m_tint[0], m_tint[1], clouds) * mix(m_grain[0], m_grain[1], b.speck)
clay = mix(clay, mix(m_burnt, 0.35 * clay, 0.5), b.spots)
clay = mix(clay, clay * 1.15, b.chip) * (0.5 + b.tone)
lime = m_joint_color * mix(m_sand[0], m_sand[1], b.speck) * (0.5 + b.tone)
ragged = fbm(freq=round(3 / size), octaves=6, gain=0.7, seed=6) - 0.5
left = (m_film + 1.1 * ragged).smoothstep(0.44, 0.52)                             # the mortar that sticks to the bricks of the original, with a torn edge
wall = mix(lime, mix(clay, lime, max(film * b.film, 0.85 * left)), b.brick) * level

rough = mix(0.92, 0.87 - 0.12 * b.spots + 0.05 * b.film + 0.05 * b.chip, b.brick)
material(relief=size, tile_size=2, base=surface(albedo=wall, metallic=0, roughness=rough, height=b.height))
