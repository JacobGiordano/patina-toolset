# painted_metal.pat: olive-drab painted steel panels over red-oxide primer. Paint chips on the panel
# edges and in a few scattered spots, the primer shows as a ring around each chip, bare steel in the
# middle; rust grows from the bare steel, runs down the paint in streaks, and dirt collects in the seams.
seed = 42

def noise(freq, seed, octaves=4, gain=0.5):
    """fbm stretched to about 0..1 (raw fbm sits mostly in 0.35-0.65)."""
    return fbm(freq=freq, octaves=octaves, gain=gain, seed=seed).levels(0.3, 0.7)

# ---- reusable fields --------------------------------------------------
panels   = tiles(count=(2, 2), gap=0.003, bevel=0.006)                 # .height .id .edge
brushed  = aniso_noise(scale=(3, 200), octaves=2, seed=1)              # fine horizontal streaks
blotch   = noise(1, 21)                                                 # large paint fading
grunge   = noise(3, 20, octaves=6, gain=0.55)
fine     = noise(24, 23, octaves=3, gain=0.6)
chipnz   = noise(5, 30, octaves=6, gain=0.6)                            # breaks up the chip outline
scuffs   = scratches(count=50, length=(0.03, 0.15), width=0.0015, angle_spread=360, depth=(0.2, 0.7), seed=5)
pitting  = worley(scale=48, seed=6).levels(0.0, 0.35).invert()          # 1 at pit centres

# ---- surfaces (bundles of channels; anything left out is not touched) -
steel = surface(
    albedo    = mix("#55585b", "#7d8083", brushed),
    metallic  = 1.0,
    roughness = 0.30 + 0.18 * brushed + 0.10 * grunge,
    height    = panels.height * 0.25,                               # shallow seams: chips read in relief
)
primer = surface(
    albedo    = mix("#5a2a1c", "#6e3624", grunge),
    metallic  = 0.0,
    roughness = 0.75,
)
paint = surface(
    albedo    = mix(mix("#3c432e", "#454c34", blotch), "#585c47", grunge.levels(0.6, 1.0) * 0.35)
                * (0.92 + 0.08 * fine),
    metallic  = 0.0,
    roughness = 0.52 + 0.12 * grunge + 0.15 * scuffs,
    height    = 0.9 + 0.1 * noise(40, 50, octaves=3),                  # orange peel
)
rust = surface(
    albedo    = ramp(noise(10, 60), stops=["#2e1609", "#6b3214", "#a4561c"]),
    metallic  = 0.0,
    roughness = 0.9,
    height    = pitting,                                                # carve profile: deepest at pit centres
)
runoff = surface(albedo=mix("#4a2412", "#6d3517", grunge), roughness=0.7, metallic=0.0)
dirt   = surface(albedo="#2a251e", roughness=0.95, metallic=0.0)

# ---- masks that read the stack ------------------------------------------
edges   = curvature(below.height, radius=0.006, strength=40).convex
wear    = edges * 0.8 + chipnz * 0.45 + scuffs * 0.6 \
          + chipnz.smoothstep(0.78, 0.86) * 0.5                           # edges, scattered chips, scuffs
exposed = (1 - mask_of("primer")).blur(0.002)
streaks = exposed.directional_blur(angle=90, length=0.10).offset(shift=(0, 0.045)) \
          * aniso_noise(scale=(160, 3), seed=7).levels(0.45, 0.8) * grunge.levels(0.4, 0.7)

material(
    relief = 0.012,          # 1.0 height unit = 1.2 % of the tile width
    base   = steel,
    layers = [
        layer("primer", primer, mask=1 - wear.smoothstep(0.86, 0.9),
              height=add(thickness=0.03)),
        layer("paint", paint, mask=1 - wear.smoothstep(0.76, 0.8),
              height=add(thickness=0.06)),
        layer("rust", rust, mask=(1 - mask_of("primer")).dilate(0.0015) * grunge.levels(0.35, 0.65),
              height=subtract(depth=0.04)),
        layer("streaks", runoff, mask=streaks.levels(0.02, 0.3) * 0.5,
              height=keep()),
        layer("dirt", dirt,
              mask=(1 - cavity(below.height, radius=0.012, strength=25)).levels(0.05, 0.45) * 0.85
                   + grunge.levels(0.7, 1.0) * 0.25,
              height=add(thickness=0.005)),
    ],
)
