# registry: real
def g0(x):
    return x

def g1(x):
    return g0(g0(x))

def g2(x):
    return g1(g1(x))

def g3(x):
    return g2(g2(x))

def g4(x):
    return g3(g3(x))

def g5(x):
    return g4(g4(x))

def g6(x):
    return g5(g5(x))

def g7(x):
    return g6(g6(x))

def g8(x):
    return g7(g7(x))

def g9(x):
    return g8(g8(x))

def g10(x):
    return g9(g9(x))

def g11(x):
    return g10(g10(x))

def g12(x):
    return g11(g11(x))

def g13(x):
    return g12(g12(x))

def g14(x):
    return g13(g13(x))

def g15(x):
    return g14(g14(x))

def g16(x):
    return g15(g15(x))

def g17(x):
    return g16(g16(x))

def g18(x):
    return g17(g17(x))

def g19(x):
    return g18(g18(x))

def g20(x):
    return g19(g19(x))

def g21(x):
    return g20(g20(x))

def g22(x):
    return g21(g21(x))

def g23(x):
    return g22(g22(x))

def g24(x):
    return g23(g23(x))

y = g24(perlin())
