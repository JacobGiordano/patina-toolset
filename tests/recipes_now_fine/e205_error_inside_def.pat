def crisp(x, lo=0.3):
    hi = lo + 0.9
    return x.levels(lo, hi)

a = crisp(perlin())
b = crisp(fbm(), lo=0.05)
