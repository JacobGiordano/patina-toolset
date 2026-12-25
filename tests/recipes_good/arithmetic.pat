# arithmetic.pat: operators on fields and numbers, constants, colours, folding.
w, h = 0.25, 0.5                     # tuple unpacking of constants
k = w * 2 + h                        # folded at compile time: 1.0

n = perlin(freq=8, seed=1)
m = fbm(scale=4, seed=2)
lifted = 0.28 + 0.15 * n             # const_gray, mul, add
inverse = 1 - m                      # sub
ratio = n / (m + 0.5)                # div
negated = -n                         # neg
both = min(n, m)
either = max(n, m, 0.1)              # folds left: max(max(n, m), 0.1)
tinted = "#2f5d3a" * n               # Color * Gray broadcasts to Color
shade = mix("#2f5d3a", "#3d7048", n) * (k - 0.2)
