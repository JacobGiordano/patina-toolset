steel = surface(albedo="#8f9296")
paint = surface(albedo="#2f5d3a")
rust = surface(albedo="#7a3b17")
seed_mask = 1 - mask_of("pain")
stray = alpha_of("paint")
material(
    base=steel,
    layers=[layer("paint", paint, mask=perlin()), layer("rust", rust, mask=seed_mask)],
)
