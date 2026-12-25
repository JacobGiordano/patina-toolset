# od_paint.pat: matte olive-drab enamel for triplanar(...) in presets/assets/crate.asset (0.5 m tile).
# Only the small-scale detail lives here: orange peel, faint spray passes, pigment speckle, dark and light
# specks (grit in the coat, dried dust), pin pits and a few faint scuffs. Large tone changes, fading, wear and dirt come from the asset (3D noise and mesh maps),
# so the tile never shows its repeat.
seed = 7

def n(freq, seed, octaves=4, gain=0.5):
    return fbm(freq=freq, octaves=octaves, gain=gain, seed=seed).levels(0.3, 0.7)

mottle = n(6, 1, octaves=5, gain=0.55)                         # thin and thick spots of the spray coat
speck  = n(64, 2, octaves=3, gain=0.75)                        # pigment grain, 2-8 mm
roller = aniso_noise(scale=(40, 3), octaves=2, seed=3).levels(0.3, 0.7)     # faint spray-pass streaks
dark   = scatter(count=900, size=0.0016, scale=(0.4, 1), value=(0.4, 1), profile="flat", softness=0.4, seed=8)
light  = scatter(count=700, size=0.0014, scale=(0.4, 1), value=(0.4, 1), profile="flat", softness=0.4, seed=9)
pits   = scatter(count=250, size=0.0012, scale=(0.5, 1), value=(0.6, 1), profile="dome", seed=10)
peel   = n(64, 5, octaves=3, gain=0.6)                         # orange peel
scuffs = scratches(count=35, bundle_size=4, bundle_width=0.03, fan=5, length=(0.03, 0.10), width=0.0012,
                   width_var=0.5, angle_spread=360, depth=(0.2, 0.6), taper=0.5, curve=0.15, breakup=0.5, seed=4)

paint = surface(
    albedo    = mix("#3f432f", "#4a4f37", mottle * 0.8 + roller * 0.2) * (0.93 + 0.12 * speck)
                * (1 - 0.35 * dark - 0.5 * pits) + light * 0.035 + scuffs * 0.018,
    metallic  = 0.0,
    roughness = 0.66 + 0.08 * (mottle - 0.5) + 0.06 * (speck - 0.5) - 0.10 * scuffs + 0.08 * light,
    height    = 0.75 + 0.18 * peel + 0.07 * mottle - 0.25 * scuffs - 0.3 * pits,
)

material(relief=0.002, base=paint)
