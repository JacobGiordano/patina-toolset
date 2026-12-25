x = levels(in_lo=0.2)
def soft(x, amount):
    return x.blur(amount)
y = soft(perlin())
