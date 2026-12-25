# macros.pat: defs expand inline at compile time; method chains work on defs too.
def crisp(x, lo=0.35, hi=0.65):
    "Narrow the value range of x."
    return x.levels(lo, hi)

def soft_crisp(x, sigma=0.004):
    sharp = crisp(x)
    return sharp.blur(sigma)

base = perlin(freq=8, seed=1)
a = crisp(base)
b = base.crisp(lo=0.2)               # method-chain sugar on a def
c = soft_crisp(perlin(freq=16, seed=3), sigma=0.01)
