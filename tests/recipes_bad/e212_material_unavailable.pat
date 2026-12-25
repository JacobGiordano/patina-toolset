# registry: small
steel = surface(albedo="#8f9296", roughness=0.3)
paint = surface(albedo="#2f5d3a")
material(base=steel, layers=[layer("paint", paint, mask=perlin(), height=add(thickness=0.1))])
