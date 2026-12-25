# Cast concrete: blow holes, tie holes where the original has them, dark runs of rain and soot where it is darker than the clean wall.
# for:     concrete walls, bunkers, bridges, dams, retaining walls, concrete floors and slabs, smooth render
# measure: --wrap x --spots dark --level
# change:  joints, joint_at (level joints between two pours: how many, height of the first, 0 = top), crumbled (how much of them has broken out)
# change:  holes (blow holes: 0 = none, 1 = badly shaken), ties (0 = no tie holes), stains (1 = as measured), streaky (1 = hard separate runs)
# change:  cloudy (drying marks), rough (grain of the surface)
use("concrete.measured.pat")

joints   = len(m_level_at)
joint_at = m_level_at[0] if joints else 0.5
crumbled = 0.4
holes    = 0.5
ties     = 1.0
stains   = 1.0
streaky  = 0.5
cloudy   = 0.4
rough    = 0.5
level    = rgb(1, 1, 1)  # brightness and tint of the whole: patina start sets it from the original

c = cast_concrete(holes=holes, ties=m_spot_at if m_spot_at else [(0.5, 0.5)], repeat=(1, 1), tie_size=ties * m_spot_size * 1.3, joints=joints, joint_at=joint_at, crumbled=crumbled, cloudy=cloudy, rough=rough, seed=1)

# stains: as much darker as the original is there, half of it a soft film, half in runs from above; and short runs out of the holes and joints.
# What is only a little darker stays a cloud
less = (m_tone / m_clean).clamp(0.05, 1)
runs = (1 - less).smoothstep(0.12, 0.3) * stains
soil = mix("#3b3735", m_range(0), 0.5) * 0.7
dark = ((1 - less.pow(0.55)) * 1.3 * runs).clamp(0, 0.95)
w = water_stains(amount=dark.blur(0.006), surface=c.tone, streaky=streaky, seed=3)
d = water_stains(source=c.drips, surface=c.tone, length=0.07, width=0.02, strength=0.4 * stains, seed=4)
wet = max(w.out, d.out)

clean = m_skin * mix(1, less.pow(-0.55), runs)                         # the colour of the wall without its runs
skin  = mix(clean * (0.5 + c.tone), soil * (0.5 + c.tone), wet)
skin  = mix(skin, soil * 0.8, 0.9 * c.holes)

material(relief=0.0075, tile="x", tile_size=4, base=surface(albedo=skin * level, metallic=0, roughness=0.86 - 0.1 * wet + 0.05 * c.sand, height=c.height))
