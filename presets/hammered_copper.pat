# Hammered copper: shallow overlapping cups, slanted and of many sizes; brown tarnish, and powdery verdigris where water stood in the dents
green = 0.5                      # how much of the copper has gone green
big   = scatter(count=700, evenness=0.3, size=0.04, scale=(0.55, 1), value=(0.6, 1),
                profile="dome", softness=1, seed=1)
small = scatter(count=900, evenness=0.2, size=0.018, scale=(0.5, 1), value=(0.3, 0.6),
                profile="dome", softness=1, seed=2)
cups  = max(big * (0.85 + 0.25 * big.uv.x), small)            # every blow struck at a slant
sheet = 0.8 * (1 - cups) + 0.3 * fbm(freq=2, octaves=3, seed=3)
dull  = fbm(freq=5, octaves=7, gain=0.6, seed=4).levels(0.3, 0.7)
wet   = 0.12 * cups + fbm(freq=4, octaves=9, gain=0.68, seed=5) + 0.10 * fbm(freq=110, octaves=4, gain=0.75, seed=8)       # in torn patches, the dents a little sooner
line  = 0.80 - 0.24 * green
brown = wet.smoothstep(line - 0.16, line)                    # tarnish comes first and reaches furthest
film  = wet.smoothstep(line - 0.02, line + 0.035)              # then a thin green film
thick = wet.smoothstep(line + 0.03, line + 0.065)               # powder only where water stood longest
d     = fine_detail(size=0.012, specks=0.5, pits=0.4, bumps=0.5, seed=6)
copper = surface(albedo=mix("#e2a882", "#a5704f", dull.pow(0.7)), metallic=1, roughness=0.22 + 0.25 * dull, height=sheet)
powder = palette(colors=[(0, "#4f8574"), (0.45, "#6fa793"), (0.75, "#8fc0ad"), (1, "#5d8f86")], size=0.03, speckle=0.35, seed=7)
material(relief=0.004, base=copper, layers=[
    layer("tarnish", surface(albedo="#93604a", roughness=0.5, metallic=1), mask=brown * (0.6 + 0.4 * dull)),
    layer("green film", surface(albedo=mix("#4a6f60", "#6d9685", d.tone), roughness=0.75, metallic=0), mask=film * (0.62 + 0.38 * d.tone)),
    layer("verdigris", surface(albedo=powder * (0.6 + 0.75 * d.tone), roughness=0.93, metallic=0, height=0.5 + 0.5 * d.height), mask=thick, height=add(thickness=0.09)),
])
