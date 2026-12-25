# Black leather seat, 50 cm across: buttons in straight rows, a cord sewn in between them, dust and lint in every groove
t      = tufted(count=(3, 3), pattern="square", button=0.038, cord=0.012, sunk=0.0, plump=0.6, wrinkle=0.3, uneven=0.4, seed=2)
soft   = fbm(freq=4, octaves=6, gain=0.6, seed=3)
bump   = worley(scale=520, bend=0.5, stretch=2, seed=4).f1
cells  = worley(scale=150, bend=0.6, seed=8).border.smoothstep(0.0, 0.25)
pebble = warp(max(1 - bump * bump, 0), by=t.pull, amount=0.2)
grain  = warp(cells, by=t.pull, amount=0.2)
fine   = fbm(freq=64, octaves=5, gain=0.9, seed=5)
dust   = fbm(freq=64, octaves=6, gain=1.0, seed=6)
lint   = scratches(count=300, length=(0.004, 0.012), width=0.0007, angle_spread=180, curve=1.0, seed=7)
settled = max(t.line * 0.8, (1 - grain) * soft.smoothstep(0.45, 0.65) * 0.2) * dust.smoothstep(0.35, 0.6)
specks = max(lint, dust.smoothstep(0.66, 0.72)) * soft.smoothstep(0.35, 0.6)
hide   = mix("#222222", "#2e2d2c", 0.6 * pebble + 0.4 * fine)
black  = mix(mix(hide, "#6e6c68", settled * 0.3), "#8f8c86", specks * 0.4)
rough  = 0.68 - 0.22 * pebble.smoothstep(0.3, 1.0) + 0.3 * settled + 0.2 * specks - 0.06 * t.rub - 0.1 * t.cord
skin   = (0.011 * pebble + 0.008 * grain) * (0.4 + 0.6 * soft.smoothstep(0.3, 0.6)) + 0.002 * fine
material(relief=0.045, tile_size=0.5, base=surface(albedo=black, roughness=rough, height=t.height + skin))
