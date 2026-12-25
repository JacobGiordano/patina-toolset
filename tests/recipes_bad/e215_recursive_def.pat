def a(x):
    return b(x)

def b(x):
    return a(x)

y = a(perlin())
