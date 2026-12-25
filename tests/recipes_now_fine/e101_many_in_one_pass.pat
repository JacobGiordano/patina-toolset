import random
n = perlin()
for i in (1, 2):
    n = n.blur(0.01)
m = n > 0.2
z = [n][0]
