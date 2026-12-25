# exemplar.pat: the three exemplar nodes, chained.
seed = 42

base  = perlin(freq=8, seed=1)
crisp = base.levels(0.35, 0.65)                 # in_lo, in_hi by position
soft  = crisp.blur(sigma=0.004)                 # sigma: fraction of the tile width
grain = perlin(freq=64, seed=2).levels(in_lo=0.2, in_hi=0.8, gamma=1.4)
