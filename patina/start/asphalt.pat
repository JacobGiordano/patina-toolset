# Asphalt: stones in bitumen, polished where the original is calm and weathered where it is busy, with its cracks and its painted lines.
# for:     asphalt, tarmac, old roads, car parks, playgrounds, tar roofs; with or without painted lines and letters
# measure: --lines dark --marks
# change:  opened (width of the cracks, 1 = as measured, 0 = no cracks), tired (side cracks and hairlines), lost (paint worn away, 0.4 = worn through)
# change:  stones (the largest, as a fraction of the width: 2 cm on 5 m = 0.004), coarse (0 = polished everywhere, 1 = weathered everywhere, 0.5 = as measured)
# change:  grit (how much sand and dust lies in the hollows and cracks, 0..1)
use("asphalt.measured.pat")

stones  = 0.0042
coarse  = 0.5
opened  = 1.0
tired   = 0.75
lost    = 0.12
grit    = 0.3
level   = rgb(1, 1, 1)  # brightness and tint of the whole: patina start sets it from the original

cloud = fbm(freq=20, octaves=6, gain=0.65, seed=12)
clot  = fbm(freq=64, octaves=5, gain=0.8, seed=14)
fine  = fine_detail(size=0.05, specks=0.35, pits=0.1, patchy=0.4, seed=5)
dirt  = fine_detail(size=0.08, specks=0.2, pits=0.25, cracks=0.15, patchy=0.5, seed=7)
raw   = (m_busy.blur(0.01) + 2 * (coarse - 0.5) + 0.5 * (cloud - 0.5)).clamp(0, 1)      # 1 = weathered: the stones stand out; 0 = polished by wheels

# the cracks of the original: 0.28 of the measured width is open, the rest are its crumbled edges; stones that have come out along them and in patches
k     = crack_open(m_lines.height * opened.clamp(0, 1), width=0.28 * m_line_width * max(opened, 0.3), crumb=0.4 * stones, reach=0.07, web=tired, seed=2)
loose = (0.06 * raw + 2 * (cloud - 0.55) + 1.2 * (clot - 0.55)).clamp(0, 0.6) * (0.25 + 0.75 * raw)
a     = aggregate(size=stones, smallest=0.2 * stones, amount=1, large=0.35, proud=1, rough=0.9, expose=0.3 + 0.7 * raw, gone=max(k.gone, loose), seed=3)

# each stone its own colour, from the darkest to the lightest of the original; a film of rubber and bitumen where it is polished
pick  = (tile_random(a.id, seed=4).value + 0.9 * (cloud - 0.5) + 0.5 * (clot - 0.5)).clamp(0, 1)
tint  = ramp(tile_random(a.id, seed=8).value, [(0, "#ffffff"), (0.55, "#fdfff8"), (0.75, "#ffeed2"), (0.9, "#e4eef4"), (1, "#d8e6ea")])
stone = m_range(pick) * (0.85 + 0.45 * pick) * tint
tar   = m_range(0.05) * 0.8
film  = (0.28 - 0.28 * raw + 0.4 * (cloud - 0.5)).clamp(0, 1)
worn  = 1.22 * (0.52 + 1.25 * fine.tone) * mix(1, (0.4 + 1.2 * clot.levels(0.25, 0.75)) * (0.5 + cloud.levels(0.2, 0.8)), 0.4 + 0.6 * raw)
road  = mix(mix(tar, stone, a.stone), m_skin * 0.8, film) * worn * (m_tone / m_mean) * (1 - 0.65 * a.hole)

# the paint lies on the stones and goes first from their tops
p     = rub_off(a.height, area=m_mark.smoothstep(0.4, 0.6), hole=a.hole, id=a.id, amount=lost, size=0.7 * stones, patch=0.09, tops=0.8, patchy=1.1, edge=0.006, thick=0.05, seed=6)
paint = mix(m_mark_color, m_skin, (0.05 + 0.3 * p.thin + 0.6 * (dirt.tint - 0.5)).clamp(0, 1)) * (0.55 + 0.9 * dirt.tone)
bumps = 0.9 * raw * (clot - 0.5) + 0.5 * (cloud - 0.5)      # not quite flat
high  = p.height + bumps * (1 - 0.6 * p.coat) + mix(0.03, 0.08, p.coat) * (fine.height - 0.5)

# sand and dust: a layer of its own that settles by height, first where stones are missing and between them; rain keeps the open cracks clean
sand  = fine_detail(size=0.0025, specks=0.8, pits=0.4, vary=0.9, seed=81)
drift = fbm(freq=5, octaves=6, gain=0.65, seed=82)                         # where more of it has gathered
dust  = mix(m_range(0.45), "#7d725f", 0.25) * (0.4 + 1.1 * sand.tone)
material(relief=0.0085, tile_size=5, base=surface(albedo=mix(road, paint, p.coat) * level, metallic=0, height=high,
    roughness=mix(0.88 - 0.12 * a.stone * (1 - raw), 0.62 + 0.15 * dirt.tint, p.coat)), layers=[
    layer("sand", surface(albedo=dust, roughness=0.95, metallic=0, height=0.4 * (drift - 0.5) + 0.05 * sand.tone), mask=k.dist.smoothstep(0.0005, 0.004) * drift.smoothstep(0.35, 0.6), height=height_max(covers=0.6 * grit, softness=0.02), small=True),
])
