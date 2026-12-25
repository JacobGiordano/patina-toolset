# panels_map.pat: a material built from named values with `patina sheet --map`, for the
# preview tests before material(...) exists. Basic nodes only.
seed = 11
panels  = tiles(count=(2, 2), gap=0.006, bevel=0.012)
grunge  = perlin(freq=6, seed=2).levels(0.3, 0.7)
ripples = waves(freq=(0, 18), shape="sine")
chips   = perlin(freq=16, seed=5).levels(0.62, 0.68)
paint   = mix(ramp(perlin(freq=4, seed=4), ["#2f5d3a", "#3d7048"]), const_color("#8f9296"), chips)
height  = panels.height + 0.03 * ripples * grunge
rough   = 0.35 + 0.3 * grunge
metal   = chips
occl    = ao(height, relief=0.02, radius=0.03)
