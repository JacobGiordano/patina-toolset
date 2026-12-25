s = surface(albedo="#808080")
p = surface(albedo="#2f5d3a")
material(base=s, layers=[layer("p", p, mask=1.5)])
m = mix("#000000", "#ffffff", -0.2)
