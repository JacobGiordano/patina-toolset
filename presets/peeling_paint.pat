# Peeling paint on weathered boards, 80 cm across: paint and primer torn off along the grain, grey wood below, lifted lips
b     = planks(count=(1, 5), length_var=0, joints=False, gap=0.004, bevel=0.003, height_var=0.2, wear=0.6, seed=1)
g     = wood_grain(uv=b.uv, id=b.id, ring_scale=3, fiber_strength=0.7, checks=0.5, knots=0.3, seed=4)
d     = fine_detail(id=b.id, size=0.04, specks=0.3, seed=6)
board = b.height * 0.8 + 0.2 * g.height * (1 - b.gap)
paint = peel_off(board, id=b.id, amount=0.42, size=0.016, stretch=6, rough=0.55, edges=0.7, curl=0.8, seed=7)      # what the weather took
prime = peel_off(board, id=b.id, amount=0.32, size=0.016, stretch=6, rough=0.55, edges=0.7, curl=0.2, seed=7)      # the primer holds a little longer
w     = weather(board, id=b.id, amount=0.35, scale=0.01, gravity="none", seed=3)
wood  = ramp(g.grain, ["#4c4640", "#756c61", "#988e80"]) * (0.65 + 0.7 * d.tone) * (0.85 + 0.3 * tile_random(b.id).value)
wood  = mix(wood, "#2b2622", max(g.checks, b.gap * 0.8))
teal  = palette(id=b.id, colors=[(0, "#6d8a82"), (0.5, "#7a978e"), (0.8, "#62796f")], size=0.12, blend=0.8, seed=8) * (0.72 + 0.56 * d.tone)
coat  = mix(mix("#a9a294", teal, 1 - paint.gone), "#c3c4b6", paint.edge * (1 - paint.gone) * 0.5)
off   = max(prime.gone, b.gap)
material(relief=0.012, tile_size=0.8, base=surface(albedo=mix(coat, wood, off), roughness=mix(0.48 + 0.2 * d.tone, 0.86, off),
         height=b.height * 0.8 + 0.2 * g.height * (1 - b.gap) * (0.35 + 0.65 * off) + 0.07 * paint.height + 0.03 * prime.height + 0.012 * d.height), layers=[
    layer("dirt", surface(albedo="#544c42", roughness=0.92), mask=w.grime * 0.45),
])
