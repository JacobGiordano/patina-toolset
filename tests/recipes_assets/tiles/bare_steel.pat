# bare_steel.pat: worn bare steel for triplanar(...) in asset recipes: brushed streaks, fine
# scratches, a little dark pitting.
seed = 11

def noise(freq, seed, octaves=4, gain=0.5):
    return fbm(freq=freq, octaves=octaves, gain=gain, seed=seed).levels(0.3, 0.7)

brushed = aniso_noise(scale=(3, 200), octaves=2, seed=1)
grunge  = noise(5, 2, octaves=6, gain=0.55)
scr     = scratches(count=120, length=(0.02, 0.1), width=0.001, angle_spread=40, depth=(0.2, 0.8), seed=3)
pits    = worley(scale=40, seed=6).levels(0.0, 0.25).invert() * noise(3, 8).levels(0.5, 0.9)

steel = surface(
    albedo    = mix(mix("#8c8f92", "#b4b7ba", brushed), "#605e5a", pits * 0.6 + grunge.levels(0.7, 1.0) * 0.2),
    metallic  = 1.0 - pits * 0.4,
    roughness = 0.28 + 0.15 * brushed + 0.12 * grunge + 0.2 * scr + 0.3 * pits,
    height    = 0.9 - 0.4 * scr - 0.5 * pits,
)

material(relief=0.002, base=steel)
