# painted_metal_lite.pat: a light version of painted_metal.pat for the speed tests.
seed = 42

panels  = tiles(count=(2, 2), gap=0.006, bevel=0.012)
brushed = perlin(freq=64, seed=1).directional_blur(0.02)
grunge  = perlin(freq=6, seed=2)
pits    = perlin(freq=28, seed=3)

steel = surface(
    albedo    = "#8f9296",
    metallic  = 1.0,
    roughness = 0.28 + 0.15 * brushed,
    height    = panels.height + 0.02 * brushed,
)
paint = surface(
    albedo    = mix("#2f5d3a", "#3d7048", perlin(freq=2, seed=4)),
    metallic  = 0.0,
    roughness = 0.42 + 0.10 * grunge,
    height    = 0.9 + 0.1 * perlin(freq=64, seed=5),
)
rust = surface(
    albedo    = ramp(perlin(freq=12, seed=6), ["#3b1d10", "#7a3b17", "#b5651d"]),
    metallic  = 0.0,
    roughness = 0.88,
    height    = 1 - pits,
)
dirt = surface(albedo="#2b241c", roughness=0.95, metallic=0.0)

worn      = perlin(freq=10, seed=8).levels(0.62, 0.7)
rust_seed = (1 - mask_of("paint")).blur(0.008).levels(0.05, 0.4)

material(
    relief = 0.012,
    base   = steel,
    layers = [
        layer("paint", paint, mask=1 - worn, height=add(thickness=0.08)),
        layer("rust", rust, mask=rust_seed * grunge.levels(0.35, 0.6), height=subtract(depth=0.20)),
        layer("ripples", surface(height=waves(freq=(0, 18), shape="sine")),
              mask=perlin(freq=2, seed=9).levels(0.55, 0.7), height=subtract(depth=0.05)),
        layer("dirt", dirt, mask=cavity(below.height, radius=0.02).levels(0.3, 0.8) * 0.8,
              height=add(thickness=0.01)),
    ],
)
