# drum_paint.pat: industrial enamel on a steel drum, for triplanar(...) in presets/assets/barrel.asset
# (0.5 m tile). Small-scale detail only: orange peel, faint runs from the spray line, pigment speckle,
# grit specks and pin pits. The colour is a neutral mid blue; the asset fades and chalks it.
seed = 17

def n(freq, seed, octaves=4, gain=0.5):
    return fbm(freq=freq, octaves=octaves, gain=gain, seed=seed).levels(0.3, 0.7)

mottle = n(5, 1, octaves=5, gain=0.55)
speck  = n(64, 2, octaves=3, gain=0.75)
runs   = aniso_noise(scale=(48, 2), octaves=2, seed=3).levels(0.35, 0.75)     # vertical spray runs
peel   = n(48, 4, octaves=3, gain=0.6)
dark   = scatter(count=700, size=0.0016, scale=(0.4, 1), value=(0.4, 1), profile="flat", softness=0.4, seed=5)
pits   = scatter(count=300, size=0.0012, scale=(0.5, 1), value=(0.6, 1), profile="dome", seed=6)

paint = surface(
    albedo    = mix("#2a405c", "#304864", mottle * 0.7 + runs * 0.3) * (0.93 + 0.12 * speck)
                * (1 - 0.3 * dark - 0.45 * pits),
    metallic  = 0.0,
    roughness = 0.44 + 0.08 * (mottle - 0.5) + 0.05 * (speck - 0.5) + 0.1 * pits,
    height    = 0.75 + 0.2 * peel + 0.05 * runs - 0.3 * pits,
)

material(relief=0.002, base=paint)
