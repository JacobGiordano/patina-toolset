acc = perlin(seed=0)
for s in (1, 2, 3):
    acc = acc + perlin(seed=s)
