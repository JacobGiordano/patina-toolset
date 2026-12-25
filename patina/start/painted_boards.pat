# Old painted boards: two coats of paint that came off the wood where the original shows it.
# for:     boards, planks, cladding, a hull, doors: painted wood with worn or peeling paint, one or several colours
# measure: --rows dark --uncut
# change:  coat (0.6 = little has come off, 1.6 = a lot), flake (size of the torn patches), depth of the seams (gap), cracks in the wood (split_)
# change:  boards that end inside the picture: measure without --uncut. Upright boards are laid down to measure them and turned back in the last lines
use("painted_boards.measured.pat")

coat   = 1.0                                                           # how much of the measured damage
flake  = 0.01                                                          # typical torn patch, fraction of the width
gap    = 0.55                                                          # how deep the seams are
shade  = 0.6                                                           # how dark they are: 0.3 = black, 1 = the colour of the original
split_ = 0.7                                                           # drying cracks along the grain
dirt   = 0.25                                                          # dirt in the seams, cracks and torn paint, damp round the joints: 0 = clean, 1 = neglected
level  = rgb(1, 1, 1)                                                  # brightness and tint of the whole: patina start sets it from the original
b  = m_pieces                                                          # the boards
wg = wood_grain(id=b.id, direction="x", ring_scale=9, fiber_scale=420, fiber_strength=0.8, splinters=0.8, knots=0.1, checks=split_, seed=5)
d  = fine_detail(id=b.id, size=0.03, specks=0.45, pits=0.15, cracks=0.35, vary=0.5, seed=2)
dw = fine_detail(size=0.01, specks=0.6, pits=0.3, vary=0.4, seed=12)
n  = fbm(freq=20, octaves=5, gain=0.7, seed=65) - 0.5

# where the paint is gone: the measured share, broken up into flakes along the grain
lost  = clamp(m_lost * 1.1 * coat + 0.3 * (wg.grain - 0.5) * m_lost.smoothstep(0.02, 0.3) + 0.6 * n * m_lost, 0, 1)
big   = peel_off(density=lost, id=b.id, amount=0.2, size=flake, rough=0.8, curl=0.6, stretch=3.5, seed=4)
small = peel_off(density=lost, id=b.id, amount=0.26, size=0.45 * flake, rough=0.7, curl=0.6, stretch=4, seed=14)
deep  = peel_off(density=lost, id=b.id, amount=0.2, size=0.9 * flake, rough=0.8, curl=0.4, stretch=4.5, seed=34)
crumb = peel_off(id=b.id, amount=0.007, size=0.004, rough=0.8, stretch=3, seed=44).gone
hold  = (lost + 0.3 * n).smoothstep(0.1, 0.16)                         # sound paint stays whole
gone  = max(max(big.gone, small.gone) * hold, crumb)                   # the upper coat is gone
bare  = max(deep.gone * gone, wg.checks * m_lost.smoothstep(0.05, 0.3))   # down to the wood

# colours: all from the original
thin  = (0.75 * wg.grain + 0.65 * lost + 0.75 * n + 0.25 * (dw.tone - 0.5)).smoothstep(0.62, 0.9)
paint = m_skin * (0.8 + 0.4 * d.tone) * (0.9 + 0.2 * wg.grain) * (1 - 0.35 * d.cracks) * (1 - 0.18 * thin)
under = m_under * (0.6 + 0.8 * dw.tone) * (0.75 + 0.5 * wg.grain)
wood  = mix(ramp(wg.grain.levels(0.2, 0.8), [(0, "#120f0e"), (0.4, "#322d2a"), (0.75, "#544f4a"), (1, "#85807a")]), m_joint_color * 0.6, 0.5) * (0.45 + 1.0 * dw.tone)
seam  = 1 - b.mask
skin  = mix(mix(paint, under, gone), wood, bare)
skin  = mix(skin, m_joint_color * shade * (0.5 + dw.tone), seam)

h = gap * b.mask * (1 - 0.2 * b.edge * b.edge) + 0.1 * (b.uv.y - 0.5) * (tile_random(b.id, seed=71).value - 0.5) + 0.05 * (wg.height - 0.5) * (1 + 1.6 * bare) + 0.05 * (1 - gone) + 0.03 * (1 - bare) + 0.03 * big.height * (1 - gone) + 0.018 * d.height - 0.05 * wg.checks
r = mix(mix(0.5 + 0.2 * thin, 0.75, gone), 0.9, max(bare, seam)) + 0.12 * (d.tint - 0.5)
def up(x):                                                             # upright boards: back to how the original stands
    return rotate90(x, turns=m_turns)

# dirt is a material of its own: its height decides where it lies, first in the seams, then in cracks and against torn paint
grit  = fine_detail(size=0.003, specks=0.7, pits=0.5, vary=0.9, seed=81)
heaps = fbm(freq=6, octaves=6, gain=0.65, seed=82)                     # where more has gathered
earth = mix("#453c31", "#28231e", heaps) * (0.4 + 1.1 * grit.tone)
joint = seam.blur(0.0015).smoothstep(0.2, 0.5)
wet   = max(seep(joint, angle=90, length=0.035, fingers=0.8, finger_width=0.02, edge=0.8, falloff=1.4, seed=83), 0.7 * seep(joint, angle=-90, length=0.02, fingers=0.9, finger_width=0.03, edge=0.8, falloff=1.4, seed=84))
wet   = (wet * (0.2 + 2.4 * heaps.levels(0.3, 0.7)) * (0.7 + 0.6 * grit.tone)).clamp(0, 1)      # in places strong, elsewhere none
material(relief=0.011, tile="x", tile_size=4, base=surface(albedo=up(skin * level), roughness=up(r), metallic=0, height=up(h)), layers=[
    layer("damp", surface(albedo=up(mix("#7d6a55", "#5f5a50", n + 0.5)), roughness=0.85), mask=up(wet) * dirt, blend_albedo="multiply", height=keep(), small=True),
    layer("dirt", surface(albedo=up(earth * level), roughness=0.95, metallic=0, height=up(0.3 * (heaps - 0.5) + 0.06 * grit.tone)), height=height_max(level=(0.5 * dirt - 0.15) * gap, fillet=0.03), small=True),
])
