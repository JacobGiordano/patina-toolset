# olive_paint.pat: olive-drab enamel for triplanar(...) in asset recipes. Soft blotches, faint
# scuffs and an orange-peel surface; no chips (the asset adds wear from the mesh's edges).
seed = 7

def noise(freq, seed, octaves=4, gain=0.5):
    return fbm(freq=freq, octaves=octaves, gain=gain, seed=seed).levels(0.3, 0.7)

blotch = noise(2, 1)
grunge = noise(6, 2, octaves=6, gain=0.55)
fine   = noise(32, 3, octaves=3, gain=0.6)
scuffs = scratches(count=40, length=(0.03, 0.12), width=0.0015, angle_spread=360, depth=(0.2, 0.6), seed=4)

paint = surface(
    albedo    = mix(mix("#3c432e", "#475036", blotch), "#5a5e48", grunge.levels(0.6, 1.0) * 0.3)
                * (0.93 + 0.07 * fine),
    metallic  = 0.0,
    roughness = 0.50 + 0.12 * grunge + 0.15 * scuffs,
    height    = 0.8 + 0.2 * noise(48, 5, octaves=3) - 0.3 * scuffs,     # orange peel, shallow scuffs
)

material(relief=0.002, base=paint)
