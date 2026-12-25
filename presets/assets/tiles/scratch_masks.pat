# scratch_masks.pat: three scratch masks packed in one tile for triplanar(...) in asset recipes.
# Not a material to look at: the asset reads the channels with split(tile.albedo):
#   r  fine hairline scratches in fans (scuffed paint, no metal)
#   g  fewer, deeper scratches that cut through to the primer or the steel
#   b  broad scuffs and rub marks (burnished, slightly glossier paint)
# Tile at 0.5 m (rendered at 512 px on a 1000 px/m atlas): hairlines 1-1.5 mm wide (1.5 texels: finer
# lines vanish in the tile render), 1.5-10 cm long.
seed = 9

def n(freq, seed, octaves=4, gain=0.5):
    return fbm(freq=freq, octaves=octaves, gain=gain, seed=seed).levels(0.3, 0.7)

zones = n(3, 1, octaves=3).smoothstep(0.35, 0.75)                 # scratches come in patches, not evenly

fine = max(scratches(density=zones, count=90, bundle_size=6, bundle_width=0.03, fan=6, length=(0.04, 0.2),
                     width=0.0026, width_var=0.6, angle=20, angle_spread=60, depth=(0.25, 1), taper=0.6,
                     curve=0.12, breakup=0.55, seed=2),
           scratches(density=zones, count=60, length=(0.03, 0.14), width=0.0024, width_var=0.5, angle=0,
                     angle_spread=180, depth=(0.2, 0.8), taper=0.5, curve=0.2, breakup=0.5, seed=3))

deep = scratches(density=zones, count=18, length=(0.03, 0.12), width=0.004, width_var=0.5, angle=0,
                 angle_spread=180, depth=(0.5, 1), taper=0.7, curve=0.15, breakup=0.6, seed=4)

rub  = (n(8, 5, octaves=4) * zones).smoothstep(0.25, 0.5) \
       * aniso_noise(scale=(64, 6), octaves=2, seed=6).smoothstep(0.5, 0.75)        # streaky rub marks

material(relief=0.002, base=surface(albedo=combine(fine.levels(0.02, 0.3), deep.levels(0.05, 0.4), rub),
                                    roughness=0.5))
