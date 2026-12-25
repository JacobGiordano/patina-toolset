# Rocky ground, 2 m across: broken stones in heaps and pans of gravel, grit in the gaps, creeping weeds, tufts of grass, dead stalks
r     = rocks(size=0.046, smallest=0.0018, large=0.5, chunky=0.6, rough=0.45, patchy=0.8, seed=4)
d     = fine_detail(id=r.id, size=0.03, specks=0.9, pits=0.02, cracks=0.3, vary=0.7, seed=5)               # each stone its own grain
stone = palette(id=r.id, colors=[(0, "#625f5c"), (0.35, "#777470"), (0.66, "#6b6967"), (0.86, "#7d7567"), (0.95, "#8a6f49")], size=0.2, pieces=0.88, seed=1)
stone = mix(stone, "#6e6c69", r.large.smoothstep(0.55, 0.8) * 0.8)                                         # the odd ones are small
stone = stone * (0.76 + 0.40 * tile_random(r.face).value) * (0.45 + 1.1 * d.tone)                           # old faces, fresh breaks
rub   = curvature(r.height, radius=0.002, strength=14).convex * d.tone.smoothstep(0.35, 0.7)                 # crests rubbed pale, here and there
stone = mix(stone, "#aaa7a0", max(d.cracks * 0.6, rub * 0.55))
soil  = palette(colors=["#4b443b", "#5d564b", "#3a342d", "#6d675c"], size=0.06, speckle=0.7, seed=8) * (0.5 + d.tone)
low   = 1 - cavity(r.height, radius=0.0025, strength=12)
grows = fbm(freq=4, octaves=5, gain=0.6, seed=9).smoothstep(0.50, 0.60) * (1 - r.large.smoothstep(0.25, 0.4))      # rooted in the gravel, not on stones
weed  = plants(habit="creeper", density=grows, count=130, size=0.07, scale=(0.35, 1), leaf=0.0028, fullness=0.7, upright=0.2, seed=15)
grass = plants(habit="grass", density=grows * 0.8 + 0.2 * r.ground, count=260, size=0.035, scale=(0.3, 1), leaf=0.0011, fullness=0.6, dead=0.5, seed=16)
bits  = plants(habit="litter", density=grows.blur(0.02) * 3 + 0.12, count=300, size=0.05, leaf=0.002, fullness=0.9, seed=17)
green = mix(ramp(tile_random(weed.id).value, ["#39442c", "#4a5535", "#5f653f"]), "#7a5a42", weed.dry) * (0.85 + 0.2 * weed.tip)
blade = mix(ramp(tile_random(grass.id).value, ["#3f4930", "#566039", "#6b6d4a"]), "#8d8062", grass.dry) * (0.65 + 0.45 * grass.uv.x)
floor = below.height.blur(0.003)
material(relief=0.046, tile_size=2.0, base=surface(albedo=mix(stone, soil, r.ground), roughness=0.69 + 0.14 * d.tone + 0.08 * r.ground, height=r.height + 0.014 * d.height), layers=[
    layer("dust", surface(albedo=soil, roughness=0.95), mask=low.smoothstep(0.2, 0.9) * 0.6, small=True),
    layer("litter", surface(albedo=ramp(tile_random(bits.id).value, ["#4a3b2d", "#6f5a44", "#8f8066"]), roughness=0.85, height=floor + 1.1 * bits.height), mask=max(bits.leaf, bits.stem), height=replace(level=0, scale=1), small=True),
    layer("grass", surface(albedo=blade, roughness=0.7, height=floor + 0.76 * grass.height), mask=grass.leaf, height=replace(level=0, scale=1), small=True),
    layer("weeds", surface(albedo=mix(mix("#6a423a", "#75594a", weed.tip), green, weed.leaf), roughness=0.65, height=floor + 1.5 * weed.height), mask=max(weed.leaf, weed.stem), height=replace(level=0, scale=1), small=True),
])
