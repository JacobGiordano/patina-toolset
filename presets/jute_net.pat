# Jute net, 25 cm across: loose hand-spun yarn, thick and thin, sleek and frayed by turns, split wisps and stray hairs all over
w     = weave(count=48, rows=54, width=0.25, across_width=0.21, rough=1, fibres=14, twist=0.4, hairs=1, seed=3)
clump = fbm(freq=28, octaves=5, gain=0.7, seed=8).smoothstep(0.25, 0.75)
yarn  = mix("#3a2b1a", "#f6dbb0", w.tone) * (0.35 + 0.65 * w.height) * (0.72 + 0.6 * clump)
hair  = mix("#4a3a26", "#bfa680", w.tone) * (0.8 + 0.4 * clump)
gloss = 0.62 + 0.30 * w.fray - 0.10 * w.tone
material(relief=0.0032, tile_size=0.25, base=surface(albedo="#aaa69e", roughness=0.8, height=0.0), layers=[
    layer("yarn", surface(albedo=yarn, roughness=gloss, height=w.height), mask=w.height.smoothstep(0.0, 0.12), height=replace(level=0, scale=1), small=True),
    layer("hairs", surface(albedo=hair, roughness=0.8, height=below.height), mask=w.hairs.smoothstep(0.0, 0.7) * (1 - w.height.smoothstep(0.0, 0.3)), height=replace(level=0, scale=1), small=True),
])
