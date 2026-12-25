# Thick old steel that rusts away in scales, 40 cm across: crusts over crusts, fresh orange where one came off
f     = broken_plates(size=0.1, smallest=0.004, stretch=1.3, stray=1, tilt=0.25, amount=0.6, small=0.7, patchy=0.8, ragged=0.8, worn=0.25, scars=0.4, seed=3)
d     = fine_detail(size=0.03, specks=0.5, pits=0.4, bumps=0.3, seed=4)
own   = tile_random(f.id, seed=5).value
crust = palette(colors=["#4a3027", "#64402c", "#7a4a2f", "#3b2d29"], size=0.14, speckle=0.6, seed=6)
fresh = f.scar * fbm(freq=6, octaves=6, seed=9).smoothstep(0.42, 0.62)                       # some hollows are new, others long brown again
rust  = mix(crust * (0.75 + 0.45 * own), "#a4622f", max(fresh * 0.75, d.bumps * 0.35)) * (0.35 + 1.3 * d.tone)
film  = fbm(freq=3, octaves=7, gain=0.6, seed=7).smoothstep(0.52, 0.66)                      # mill scale: dark, a little smoother
rust  = mix(rust, "#33302f", film * (1 - fresh) * 0.6)
material(relief=0.014, tile_size=0.4, layers=[], base=surface(albedo=mix(rust, "#241d1a", max(f.gap * 0.8, d.pits * 0.7)),
         roughness=0.86 - 0.18 * film + 0.12 * (d.tone - 0.5), height=f.height + 0.06 * d.height + 0.15 * fbm(freq=3, octaves=5, seed=8)))
