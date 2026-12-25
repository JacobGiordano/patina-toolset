# Soft leather: round-bottomed folds and creases over a pebbled grain
grain  = worley(scale=96, bend=0.6, seed=1).edge.smoothstep(0.0, 0.45)
folds  = scratches(count=22, length=(0.25, 0.5), width=0.03, width_var=0.5, curve=0.5, angle=20,
                   angle_spread=70, depth=(0.4, 1.0), profile="round", seed=2)
fine   = scratches(count=60, length=(0.08, 0.2), width=0.01, width_var=0.5, curve=0.4, angle=20,
                   angle_spread=90, depth=(0.2, 0.6), profile="round", seed=3)
crease = max(folds, fine)
tone   = mix("#4a2c18", "#6b4226", fbm(freq=5, octaves=4, seed=4)) * (1 - 0.25 * crease)
leather = surface(albedo=tone * (0.9 + 0.1 * grain), roughness=0.5 + 0.15 * crease,
                  height=0.25 * grain - 0.8 * crease)
material(relief=0.01, base=leather)
