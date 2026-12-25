def soft(x, amount=0.01):
    return x.blur(sigma=amount)

a = soft(perlin(), amout=0.02)
