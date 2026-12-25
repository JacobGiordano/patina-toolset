# A thick heap of chopped wood: split pieces and chips of every size that rest on each other, each its own shade from the original's range.
# for:     wood chips, bark mulch, straw, twigs, forest litter, splinters: many loose pieces that hide the ground
# measure: --wrap both
# change:  long_ and broad (measure one of the longest pieces in the original), heap (below 1.2 the ground shows), spread (how different the shades are)
# change:  straw: broad 0.03, torn 0.3; twigs: broad 0.05, split 0.1, chips 0, bend 0.5; bark: broad 0.3, chips 0.6
use("wood_chips.measured.pat")

heap  = 2.0                                                            # how thick it lies: below 1.2 the ground shows
long_ = 0.07                                                           # half the length of the longest pieces, fraction of the width
broad = 0.17                                                           # width for the length: 0.05 straw, 0.08 sticks, 0.17 chopped wood
spread = 1.0                                                           # how much lighter and darker single pieces are
soil  = 0.12                                                           # 0 = freshly chopped, 0.12 = some earth in the gaps, 0.5 = has lain outside for long, 1 = trodden into the ground
hurt  = 0.75                                                           # slivers split off, flakes lifted out: 0.3 = clean cut, 1 = shredded
level = rgb(1, 1, 1)                                                   # brightness and tint of the whole: patina start sets it from the original

low = debris(size=0.55 * long_, smallest=0.004, wide=broad, amount=heap, small=1, split=0.7, chips=0.2, bend=0.15, torn=1.6, chipped=hurt, patchy=0, seed=3)
top = debris(ground=0.5 * low.height, size=long_, smallest=0.012, wide=broad, amount=0.4 * heap, small=0.8, split=0.8, chips=0.15, bend=0.12, torn=1.7, chipped=hurt, patchy=0.3, seed=8)
on  = top.cover
h   = max(0.5 * low.height, top.height)
d1  = fine_detail(id=low.id, size=0.012, specks=0.25, pits=0.05, vary=0.6, seed=2)
d2  = fine_detail(id=top.id, size=0.02, specks=0.35, pits=0.15, vary=0.8, seed=5)
fib = top.grain.levels(0.18, 0.82)                                     # fibres along each piece

# each piece its own shade from the original's range: old grey ones below, pale fresh ones on top, fibres along every piece
t1  = 0.42 + 0.45 * (low.tint - 0.5) + spread * 1.0 * (tile_random(id=low.id, seed=4).value - 0.5)
t2  = 0.58 + 0.75 * (top.tint - 0.5) + spread * 1.35 * (tile_random(id=top.id, seed=5).value - 0.5) + 0.15 * (top.large - 0.4)
c1  = m_range(t1.clamp(0, 0.9) + 0.3 * (low.grain - 0.5)) * (0.62 + 0.72 * low.grain) * (0.7 + 0.6 * d1.tone) * (1 - 0.6 * low.crack) * (1 + 0.3 * low.end)
c2  = m_range(t2.clamp(0, 0.9) + 0.4 * (fib - 0.5)) * (0.55 + 0.8 * fib) * (0.7 + 0.6 * d2.tone) * (1 - 0.7 * top.crack) * (1 + 0.25 * top.end)
c2  = c2 * mix("#e2d6c8", "#f4f7fa", top.tint.smoothstep(0.3, 0.7))           # browner and greyer along each piece
c2  = mix(c2, m_range(0.85) * (0.6 + 0.6 * fib) * "#fff0dc", 0.55 * top.end * (0.3 + top.tint))   # fresh wood where it broke
c1  = c1 * palette(id=low.id, colors=["#ffffff", "#f2e6da", "#e8ecf0"], size=0.05, pieces=0.8, seed=6)
deep = (cavity(h, radius=0.012, strength=3)).clamp(0, 1)               # damp and dark between them
wood  = mix(mix("#241c18" * (0.5 + d1.tone), c1, low.cover), c2, on) * (0.2 + 0.9 * deep) * (m_tone / m_mean).clamp(0.6, 1.5).pow(0.8)
grime = (fbm(freq=30, octaves=6, gain=0.75, seed=13) + 0.4 * (tile_random(mix_id(low.id, top.id, on), seed=16).value - 0.5) + 0.4 * (0.5 - mix(low.grain, fib, on)) + 0.25 * mix(low.crack, top.crack, on)).smoothstep(0.3, 0.75)
wood  = wood * mix("#ffffff", "#7d6650", 0.9 * grime * min(soil * 3, 1))   # some pieces are nearly clean, others stained along the grain

# soil is a material of its own: its height decides where it lies, so it fills the gaps and the big pieces stick out
heaps = fbm(freq=4, octaves=4, gain=0.5, seed=31)                      # where it lies thicker: any map works here, also brush strokes (layout(...).mask.blur(0.03))
sand  = fine_detail(size=0.0035, specks=0.7, pits=0.5, vary=0.9, seed=32)
loose = fbm(freq=40, octaves=6, gain=0.75, seed=33)
damp  = fbm(freq=6, octaves=6, gain=0.6, seed=36).smoothstep(0.35, 0.65)
lumps = rocks(density=heaps.smoothstep(0.42, 0.62), size=0.014, smallest=0.003, large=0.25, amount=0.45, patchy=0.6, chunky=0.7, rough=0.9, rounding=0.7, seed=34)
dirt  = level * m_range(0.5) * mix("#e8cfb0", "#a98f78", damp) * (0.5 + 0.45 * sand.tone + 0.5 * (loose - 0.4))
bed   = 0.12 * heaps + 0.05 * loose + 0.012 * sand.tone
earth = surface(albedo=dirt, roughness=0.95 - 0.12 * damp, metallic=0, height=bed)
clods = surface(albedo=dirt * (0.75 + 0.5 * tile_random(id=lumps.id, seed=35).value), roughness=0.95, metallic=0, height=bed + 0.10 * (lumps.height - 0.35))
dust  = (alpha_of("soil").blur(0.006) * 1.6 + 0.5 * (loose - 0.5)).smoothstep(0.25, 0.9) * 0.6
material(relief=0.07, tile_size=1, base=surface(albedo=wood * 1.2 * level, roughness=0.85 + 0.12 * (d2.tone - 0.5), metallic=0, height=h + 0.012 * (fib - 0.5) * on), layers=[
    layer("soil", earth, height=height_max(covers=0.5 * soil, fillet=0.02)),       # covers: the share of the picture it hides
    layer("clods", clods, mask=1 - lumps.ground, height=height_max(covers=0.4 * soil, softness=0.004), small=True),
    layer("dust", surface(albedo=dirt * 1.1, roughness=0.95), mask=dust, height=keep(), small=True),      # on the wood beside it
])
