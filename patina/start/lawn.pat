# Grass from above, blade by blade: a dark mat, three layers of tufts that each lie their own way, fresh and dry blades mixed, all in the original's colours.
# for:     lawn, meadow, pasture, dry grass, moss-like short turf: ground covered by blades
# measure: --wrap both
# change:  bare (share of open ground, where the original is least green)
# change:  long_ and thin (measure one blade in the original), straw (share of dry blades), lean and way (0 = every way, 0.7 = combed), short grass: upright 0.4
use("lawn.measured.pat")

long_   = 0.024                                                        # how far a tuft reaches: a blade of 6 cm on a lawn 2.5 m wide = 0.024
thin    = 0.0012                                                       # width of a blade
straw   = 0.55                                                         # share of dry blades: 0 = after the rain, 0.4 = late summer, 0.9 = burnt
bare    = 0.0                                                          # share of open, trodden ground: it lies where the original is least green
lean    = 0.65                                                         # how far they lie one way, 0..1, and which: 90 = up, 270 = down
way     = 90
upright = 0.15
level   = rgb(1, 1, 1)  # brightness and tint of the whole: patina start sets it from the original

place = level * warp(m_color, amount=0.015, freq=24)                           # the original's colour here, its cells no longer visible
clump = fbm(freq=30, octaves=4, gain=0.65, seed=3).levels(0.33, 0.67)  # where it grows thicker
gust  = 0.45 + 1.1 * fbm(freq=56, octaves=4, gain=0.7, seed=41).levels(0.3, 0.7)        # tufts in the light, hollows in the dark
yellow = fbm(freq=12, octaves=5, gain=0.65, seed=32).levels(0.3, 0.7)  # where the dry ones gather

# open ground: where the original is greyer than elsewhere, with a ragged border
parts = split(m_color)
grey  = auto_levels(warp((0.5 * parts.b / max(parts.g, 0.004)).clamp(0, 1), amount=0.02, freq=20))
open_ = (grey + 0.7 * (fbm(freq=16, octaves=6, gain=0.65, seed=51) - 0.5) + bare - 0.95).smoothstep(-0.06, 0.12) * min(bare * 10, 1)
grows = 1 - open_

mat  = plants(habit="litter", density=1 - 0.75 * open_, count=5000, size=0.7 * long_, scale=(0.4, 1), leaf=0.8 * thin, fullness=0.9, dead=1, seed=20)
low  = plants(habit="grass", density=grows, count=5000, size=long_, scale=(0.5, 1), leaf=thin, fullness=0.36, upright=0, dead=0.5, lean=0.8 * lean, angle=way + 170, seed=25)
mid  = plants(habit="grass", density=grows, count=5000, size=long_, scale=(0.4, 1), leaf=thin, fullness=0.3, upright=upright, dead=0.4, lean=lean, angle=way - 15, seed=23)
top  = plants(habit="grass", density=(0.3 + 0.7 * clump) * grows, count=5000, size=1.15 * long_, scale=(0.4, 1), leaf=thin, fullness=0.24, upright=upright, dead=0.3, lean=lean, angle=way, seed=22)

def blade(id, tuft, dry, along, across, light):                        # every blade its own shade; whole tufts lighter or darker; dark at the root
    own   = tile_random(id, seed=1).value
    of    = tile_random(tuft, seed=3).value
    isdry = (tile_random(id, seed=12).value + 0.25 * dry + 0.5 * (yellow - 0.5) + straw - 0.95).smoothstep(-0.08, 0.08)
    fresh = mix("#a4e650", "#eaff96", 0.6 * own + 0.4 * of)              # greener than the average of the place
    dead  = mix("#e6d4e0", "#fff0ff", own)                                # paler and greyer than it
    shade = (0.35 + 0.8 * along) * (0.35 + 1.5 * tile_random(id, seed=9).value.pow(1.7)) * (0.4 + 1.5 * tile_random(tuft, seed=14).value.pow(1.6))
    rib   = 1 - 0.2 * abs(across - 0.5).smoothstep(0.12, 0)
    return place * mix(fresh * 1.7, dead * 3.4, isdry) * shade * rib * light * gust
floor = below.height.blur(0.002)
dirt  = fine_detail(size=0.02, specks=0.5, pits=0.3, bumps=0.4, vary=0.6, seed=4)
damp  = fbm(freq=9, octaves=6, gain=0.6, seed=56).smoothstep(0.35, 0.65)
crumb = fbm(freq=64, octaves=5, gain=0.8, seed=62)
earth = place * mix("#fff6ea", "#c0aa90", damp) * (0.35 + 0.7 * dirt.tone + 1.2 * (crumb - 0.35))
soil  = mix(place * "#d8c8b0" * (0.3 + 0.3 * dirt.tone), earth, open_)
layers = [
    layer("mat", surface(albedo=blade(mat.id, mat.plant, 1, 0.6, mat.uv.y, 0.6), roughness=0.88, height=floor + 0.03 + mat.height), mask=mat.leaf, height=replace(level=0, scale=1), small=True),
    layer("low", surface(albedo=blade(low.id, low.plant, low.dry, low.uv.x, low.uv.y, 0.8), roughness=0.8, height=floor + 0.05 + low.height), mask=low.leaf, height=replace(level=0, scale=1), small=True),
    layer("mid", surface(albedo=blade(mid.id, mid.plant, mid.dry, mid.uv.x, mid.uv.y, 1.1), roughness=0.72, height=floor + 0.07 + 1.2 * mid.height), mask=mid.leaf, height=replace(level=0, scale=1), small=True),
    layer("top", surface(albedo=blade(top.id, top.plant, top.dry, top.uv.x, top.uv.y, 1.5), roughness=0.66, height=floor + 0.09 + 1.5 * top.height), mask=top.leaf, height=replace(level=0, scale=1), small=True),
]
if bare > 0:                                                           # loose earth is a material of its own: it runs over the roots, and the tufts stand out of it
    loose = 0.18 * fbm(freq=10, octaves=7, gain=0.65, seed=59) + 0.3 * crumb + 0.05 * dirt.height
    clod  = rocks(density=open_ * fbm(freq=8, octaves=4, seed=63).levels(0.35, 0.65), size=0.016, smallest=0.002, large=0.2, amount=0.6, patchy=0.8, chunky=0.6, rough=1, rounding=0.9, seed=57)
    bits  = debris(size=0.022, smallest=0.004, wide=0.05, amount=0.35, small=0.8, split=0.2, chips=0.05, bend=0.5, patchy=0.8, seed=58)
    layers += [
        layer("earth", surface(albedo=earth, roughness=0.95, height=loose), height=height_max(level=0.55 * open_.blur(0.006) - 0.16, fillet=0.05)),
        layer("clods", surface(albedo=earth * (0.75 + 0.6 * tile_random(id=clod.id, seed=60).value), roughness=0.95, height=below.height.blur(0.003) + 0.4 * (clod.height - 0.42) + 0.06 * crumb), mask=open_ * (1 - clod.ground), height=height_max(softness=0.01), small=True),      # half sunk in it
        layer("stalks", surface(albedo=place * mix("#d8bc94", "#fff4dc", tile_random(id=bits.id, seed=61).value) * (0.5 + 1.4 * bits.grain), roughness=0.9, height=bits.height), mask=open_ * bits.cover, height=add(thickness=0.3), small=True),
    ]
material(relief=0.014, tile_size=2.5, base=surface(albedo=soil, roughness=0.95, height=0.25 * clump + 0.1 * fbm(freq=64, seed=1) + 0.35 * open_ * dirt.height), layers=layers)
