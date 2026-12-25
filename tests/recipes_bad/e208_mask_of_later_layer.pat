steel = surface(albedo="#8f9296", metallic=1.0)
paint = surface(albedo="#2f5d3a")
rust = surface(albedo="#7a3b17")
material(
    base=steel,
    layers=[
        layer("paint", paint, mask=mask_of("rust")),
        layer("rust", rust, mask=mask_of("rust")),
    ],
)
