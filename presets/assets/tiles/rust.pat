# rust.pat: corroded steel for triplanar(...) in asset recipes (0.25-0.5 m tile). Dark brown scale with
# orange powdery bloom, black pits and a few flakes; fully rough and non-metallic. The asset decides where
# it shows (exposed chips, hoops, flange joints) and how thick it is.
seed = 13

def n(freq, seed, octaves=4, gain=0.5):
    return fbm(freq=freq, octaves=octaves, gain=gain, seed=seed).levels(0.3, 0.7)

scale_ = n(8, 1, octaves=6, gain=0.6)                         # thickness of the scale
bloom  = n(20, 2, octaves=5, gain=0.65).smoothstep(0.55, 0.8)   # orange powder
pits   = worley(scale=40, seed=3)
pitm   = pits.f1.levels(0.0, 0.3).invert() * pits.id.smoothstep(0.6, 0.7) * n(5, 4).smoothstep(0.4, 0.7)
flakes = worley(scale=14, bend=0.6, seed=5).border.smoothstep(0.0, 0.03).invert() * n(6, 6).smoothstep(0.55, 0.75)
grain  = n(64, 7, octaves=3, gain=0.75)

rust = surface(
    albedo    = mix(ramp(scale_, stops=["#2a170e", "#43261a", "#5e3520"]), "#8a4e26", bloom * 0.6)
                * (0.9 + 0.18 * grain) * (1 - 0.45 * pitm) * (1 - 0.2 * flakes),
    metallic  = 0.0,
    roughness = 0.82 + 0.08 * grain + 0.06 * bloom,
    height    = 0.5 + 0.35 * scale_ + 0.15 * grain - 0.4 * pitm - 0.2 * flakes,
)

material(relief=0.004, base=rust)
