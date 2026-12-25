# outputs.pat: multi-output nodes, named outputs, pair and choice parameters.
seed = 7
panels = tiles(count=(2, 2), gap=0.006, bevel=0.012)
pits = worley(scale=28, metric="manhattan", seed=3)
streaks = aniso_noise(scale=(3, 200), seed=1)
ripples = waves(freq=(0, 18), shape="sine")
height = panels.height
edges = panels.edge.levels(0.1, 0.9)
per_tile = panels.id.tile_random(seed=4)
carve = 1 - pits.f1
normals = normal_from_height(height, strength=2)
