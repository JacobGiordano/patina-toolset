# bare_steel.pat: worn bare mild steel for triplanar(...) in asset recipes (paint chips, rubbed handles,
# bolt heads). Fine abrasion streaks in all directions, a darker grey-brown tarnish in patches and a few
# pits; never mirror-bright (worn steel on a prop is 0.3-0.5 roughness).
seed = 11

def n(freq, seed, octaves=4, gain=0.5):
    return fbm(freq=freq, octaves=octaves, gain=gain, seed=seed).levels(0.3, 0.7)

# abrasion: one soft brushing direction, broken by cloudy patches (two crossed streak fields make a plaid)
abrade  = aniso_noise(scale=(4, 128), octaves=2, seed=1) * 0.6 + n(24, 2, octaves=4, gain=0.6) * 0.4
tarnish = n(6, 3, octaves=6, gain=0.55)
scr     = scratches(count=150, length=(0.01, 0.06), width=0.002, width_var=0.5, angle_spread=180,
                    depth=(0.2, 0.9), taper=0.5, breakup=0.4, seed=4)
pitc    = worley(scale=60, bend=0.8, seed=5)
pits    = pitc.f1.levels(0.0, 0.2).invert() * pitc.id.smoothstep(0.82, 0.86) * n(4, 6).smoothstep(0.5, 0.75)   # a pit in a few cells only

steel = surface(
    albedo    = mix(mix("#6e7073", "#8d8f91", abrade), "#625c54", tarnish.smoothstep(0.5, 0.8) * 0.6 + pits * 0.6)
                + scr * 0.05,
    metallic  = 1.0,
    roughness = 0.36 + 0.10 * abrade + 0.14 * tarnish.smoothstep(0.45, 0.8) - 0.08 * scr + 0.25 * pits,
    height    = 0.9 - 0.3 * scr - 0.5 * pits,
)

material(relief=0.002, base=steel)
