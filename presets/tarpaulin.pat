# Green tarpaulin, 2 m across: two strips sewn together, folded up for years, spread out by hand; rubbed pale on the ridges, lint and chalky stains
f     = folded(count=(6, 7), fold=0.45, rumple=0.58, crumple=0.5, stiff=0.5, uneven=0.6, seed=2)
s     = sewn_seam(count=2, at=0.47, kind="lap", width=0.014, stitch=0.0022, thread=0.0007, pucker=0.3, rough=0.9, seed=1)
w     = weave(count=2000, width=1.4, rough=0.7, fibres=10, hairs=0.1, seed=3)
soft  = fbm(freq=5, octaves=8, gain=0.7, seed=4)
fuzz  = fbm(freq=64, octaves=5, gain=0.8, seed=5)
yarn  = aniso_noise(scale=(12, 500), octaves=4, gain=0.6, seed=7)
lint  = fbm(freq=64, octaves=6, gain=1.0, seed=8)
scuff = scratches(count=300, length=(0.01, 0.06), width=0.0006, angle_spread=180, curve=0.4, seed=6) * soft.smoothstep(0.45, 0.6)
rub   = f.crease * 0.2 + scuff * 0.4 + s.band * soft.smoothstep(0.5, 0.7) * 0.25 + lint.smoothstep(0.66, 0.72) * 0.5
cloth = mix("#35503c", "#4e6e56", 0.3 * soft + 0.2 * w.tone + 0.25 * fuzz + 0.25 * yarn)
chalk = soft.smoothstep(0.62, 0.7) * fuzz.smoothstep(0.4, 0.65) * 0.3
dirt  = mix(mix(cloth, "#8ba890", rub), "#8a837a", chalk)
hem   = mix(dirt, "#6b5138", s.line * fuzz.smoothstep(0.35, 0.6) * 0.7)
tarp  = mix(hem, "#1d2a22", max(s.thread, lint.smoothstep(0.34, 0.28)))
fine  = 0.004 * max(w.height, 0.5) + 0.018 * fuzz + 0.004 * yarn
material(relief=0.031, tile_size=2.0, base=surface(albedo=tarp, roughness=0.82 + 0.08 * w.fray, height=f.height + 0.07 * s.height + fine))
