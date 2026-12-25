# pipe_paint.pat: brush-applied industrial grey enamel for triplanar(...) in presets/assets/pipe.asset
# (0.5 m tile). Small-scale detail only: brush marks, uneven film, pigment speckle, grit, pin pits and
# fine crazing where the old paint has dried out. The asset decides fading, peeling, rust and dirt.
seed = 19

def n(freq, seed, octaves=4, gain=0.5):
    return fbm(freq=freq, octaves=octaves, gain=gain, seed=seed).levels(0.3, 0.7)

mottle = n(5, 1, octaves=5, gain=0.55)
speck  = n(64, 2, octaves=3, gain=0.75)
brush  = aniso_noise(scale=(6, 90), octaves=3, gain=0.6, seed=3).levels(0.3, 0.7)      # brush strokes
craze  = worley(scale=40, bend=0.5, seed=4).edge.smoothstep(0.0, 0.04).invert() * n(4, 5).smoothstep(0.5, 0.75)
dark   = scatter(count=800, size=0.0016, scale=(0.4, 1), value=(0.4, 1), profile="flat", softness=0.4, seed=6)
pits   = scatter(count=300, size=0.0012, scale=(0.5, 1), value=(0.6, 1), profile="dome", seed=7)

paint = surface(
    albedo    = mix("#5f625e", "#6a6d68", mottle * 0.6 + brush * 0.4) * (0.93 + 0.12 * speck)
                * (1 - 0.3 * dark - 0.45 * pits - 0.25 * craze),
    metallic  = 0.0,
    roughness = 0.58 + 0.08 * (mottle - 0.5) + 0.08 * (brush - 0.5) + 0.12 * craze + 0.1 * pits,
    height    = 0.7 + 0.2 * brush + 0.1 * speck - 0.35 * craze - 0.3 * pits,
)

material(relief=0.002, base=paint)
