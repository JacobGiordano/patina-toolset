# painted_metal.pat: an example on stand-in nodes (ramp -> mix, edge_wear -> a def).
seed = 42

def edge_wear(h, radius=0.006, amount=0.55, breakup=None):
    return edge_wear_node(h, radius=radius, amount=amount, breakup=breakup)

panels  = tiles(count=(2, 2), gap=0.006, bevel=0.012)
brushed = aniso_noise(scale=(3, 200), seed=1)
grunge  = fbm(scale=3, octaves=6, seed=2).warp(amount=0.03, seed=7)
pits    = worley(scale=28, seed=3)

steel = surface(
    albedo    = "#8f9296",
    metallic  = 1.0,
    roughness = 0.28 + 0.15 * brushed,
    height    = panels.height + 0.02 * brushed,
)
paint = surface(
    albedo    = mix("#2f5d3a", "#3d7048", fbm(scale=2, octaves=4, seed=4)),
    metallic  = 0.0,
    roughness = 0.42 + 0.10 * grunge,
    height    = 0.9 + 0.1 * fbm(scale=64, octaves=2, seed=5),
)
rust = surface(
    albedo    = mix("#3b1d10", "#b5651d", fbm(scale=12, octaves=5, seed=6)),
    metallic  = 0.0,
    roughness = 0.88,
    height    = 1 - pits.f1,
)
dirt = surface(albedo="#2b241c", roughness=0.95, metallic=0.0)

worn      = edge_wear(below.height, radius=0.006, amount=0.55, breakup=grunge)
rust_seed = (1 - mask_of("paint")).blur(0.008).levels(0.05, 0.4)

material(
    relief = 0.012,
    base   = steel,
    layers = [
        layer("paint", paint, mask=1 - worn, height=add(thickness=0.08)),
        layer("rust", rust, mask=rust_seed * grunge.levels(0.35, 0.6), height=subtract(depth=0.20)),
        layer("ripples", surface(height=waves(freq=(0, 18), shape="sine")),
              mask=fbm(scale=2, octaves=3, seed=9).levels(0.55, 0.7), height=subtract(depth=0.05)),
        layer("dirt", dirt, mask=cavity(below.height, radius=0.02).levels(0.3, 0.8) * 0.8,
              height=add(thickness=0.01)),
    ],
)
