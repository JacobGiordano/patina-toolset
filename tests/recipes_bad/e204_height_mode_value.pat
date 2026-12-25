s = surface(albedo="#808080")
p = surface(albedo="#2f5d3a")
material(base=s, layers=[layer("p", p, mask=0.5, height=0.2), p])
