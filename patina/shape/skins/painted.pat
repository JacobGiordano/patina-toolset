# Paint on metal: chipped where this shape gets knocked, scratched, dirty where nobody wipes, dusty where dust can lie.
# The lines up to "how it is made" are filled in by m.stuff(..., worn=, dirt=, dust=, rust=). Lengths in metres.
base  = surface(albedo="#7c1f1a", roughness=0.36, metallic=0, height=0)     # the paint when it was new
under = surface(albedo="#77767a", roughness=0.42, metallic=1)       # what a deep chip shows
worn  = 0.5
dirt  = 0.4
dust  = 0.3
rust  = 0.0
chip  = 0.004                                                       # how wide a typical chip is
big   = 0.5                                                         # how large the whole thing is
s     = 0                                                           # another number: the same wear in other places

# ------------------------------------------------------------ how it is made
p = thing.position
n = thing.normal_ws
P = split_vec3(p)
wall = 1 - abs(n.z).smoothstep(0.5, 0.85)

def cloud(size, k, octaves=5, gain=0.5):                            # patches about as large as size, 0 to 1
    return fbm3d(p, scale=0.6 / size, octaves=octaves, gain=gain, seed=s + k).levels(0.28, 0.72)

# where it gets knocked: edges and what sticks out, in runs, with clean stretches between them
out    = max(thing.edges, 0.68 * thing.corners.smoothstep(0.15, 0.95))
runs   = 0.65 * cloud(chip * 11, 1, 4, 0.55) + 0.45 * cloud(big * 0.22, 17, 2)
knock  = out * (runs.smoothstep(0.25, 0.85) * 1.15 + 0.12)

# chips are bites with a torn outline: cells of different sizes, bent by a fine noise
torn   = cloud(chip * 0.7, 2, 6, 0.62) - 0.5
bent   = vec3(P.x + (cloud(chip * 1.1, 3, 5, 0.6) - 0.5) * chip * 1.5, P.y + (cloud(chip * 1.1, 4, 5, 0.6) - 0.5) * chip * 1.5, P.z + (cloud(chip * 1.1, 5, 5, 0.6) - 0.5) * chip * 1.5)
c0     = worley3d(bent, scale=0.25 / chip, seed=s + 15)
c1     = worley3d(bent, scale=0.7 / chip, seed=s + 6)
c2     = worley3d(bent, scale=1.9 / chip, seed=s + 7)
bite   = (c0.id - 0.5) * 0.42 + (c1.id - 0.5) * 0.34 + (c2.id - 0.5) * 0.18 + torn * 0.40
stray  = c1.id.smoothstep(0.88, 0.92) * cloud(big * 0.18, 8, 3).smoothstep(0.45, 0.8)                                   # single nicks on open faces
field  = knock + bite * (0.22 + 0.55 * out) + stray * 0.42 * worn - (1.10 - 0.86 * worn)
deep   = field.smoothstep(-0.01, 0.03) * worn.smoothstep(0, 0.03)    # down to the metal
thin   = field.smoothstep(-0.09, -0.055) * worn.smoothstep(0, 0.03) # down to the primer: a border round every chip
rub    = (out * (0.35 + 0.75 * runs) + torn * 0.3 - (0.9 - 0.7 * worn)).smoothstep(0, 0.45)                             # paint worn thin and dull by hands

# scratches: many hairlines in the gloss, few that go through; none in the hollows
open_  = (1 - thing.hollows.smoothstep(0.05, 0.4)) * thing.ao.smoothstep(0.25, 0.6)
hair   = scratches3d(p, n, density=clamp(150 / (big * big), 40, 4000) * worn, length=(big * 0.015, big * 0.10), width=clamp(big * 0.0009, 0.0002, 0.0007), spread=180, bundle_size=4, bundle_width=chip, seed=s + 9) * open_
cut    = scratches3d(p, n, density=clamp(40 / (big * big), 10, 1000) * worn * worn, length=(big * 0.02, big * 0.12), width=clamp(big * 0.0016, 0.0004, 0.0012), depth=(0.4, 1), spread=180, bundle_size=2, bundle_width=chip * 0.6, seed=s + 10) * open_

# dirt: a greasy film in patches, a crust in hollows and dark corners, runs below them down the walls
film   = cloud(big * 0.14, 11, 6, 0.6)
fine   = cloud(chip * 0.7, 12, 6, 0.68)
streak = fbm3d(vec3(P.x, P.y, P.z * 0.03), scale=1.6 / chip, octaves=5, gain=0.65, seed=s + 13).levels(0.32, 0.68) * wall
runs_  = thing.drips * streak.smoothstep(0.25, 0.85)                # below something that holds water
seat   = max(thing.hollows.smoothstep(0.3, 1), (1 - thing.ao).smoothstep(0.4, 0.95) * 0.7)
grime  = (seat * (0.55 + 0.6 * film) + runs_ * 0.55 + (film - 0.5) * 0.5 + (streak - 0.35) * 0.35 * film + (fine - 0.5) * 0.5 + (cloud(chip * 4, 25, 5, 0.6) - 0.5) * 0.5 + dirt * 0.9 - 0.70).smoothstep(0.0, 0.55) * dirt.smoothstep(0, 0.15) * (0.45 + 0.4 * seat)
haze   = clamp(film * 0.5 + seat * 0.5 + runs_ * 0.6 + thing.drips * 0.15, 0, 1) * dirt * 0.45                          # thin and brown, the colour below still shows
settle = (thing.sky * (0.75 + 0.5 * film) + thing.hollows * thing.sky * 0.6 + (fine - 0.5) * 0.18 - (0.95 - 0.75 * dust)).smoothstep(0, 0.6) * dust.smoothstep(0, 0.1)

# rust: from the chips outwards, and down the wall below them
red    = (field + torn * 0.35 + (rust - 0.75) * 0.9).smoothstep(-0.02, 0.1) * rust.smoothstep(0, 0.1)

faded  = thing.sky * worn * 0.22                                     # bleached by the sun from above
paint  = mix(base.albedo, "#a8a49b", faded) * (0.90 + 0.20 * cloud(big * 0.3, 14, 5, 0.6)) * (1 + 0.15 * rub)
gloss  = base.roughness + 0.14 * (film - 0.5) + 0.25 * hair + 0.2 * rub * worn + 0.08 * worn
coat   = clamp((1 - thin) * (1 - rub * 0.6) * (1 - cut) * (1 - hair * 0.5) * (1 - grime) * (1 - haze * 0.6) * (1 - settle), 0, 1)

material(base=surface(albedo=mix(paint, "#cfc9bd", hair * 0.22), roughness=gloss, metallic=base.metallic, height=base.height), layers=[
    layer("primer", surface(albedo=mix("#6f6a62", "#857f74", fine), roughness=0.72), mask=thin, height=subtract(depth=0.00008)),
    layer("metal", surface(albedo=under.albedo * (0.6 + 0.4 * fine), roughness=clamp(under.roughness + 0.12 + 0.2 * (fine - 0.3), 0, 1), metallic=under.metallic), mask=deep, height=subtract(depth=0.00012)),
    layer("tarnish", surface(albedo=mix("#3a2f27", "#6a5443", fine), roughness=0.72), mask=deep * (cloud(chip * 1.6, 16, 5, 0.6) - 0.35 * thing.edges + 0.1).smoothstep(0.35, 0.8) * 0.75, height=keep()),
    layer("cuts", surface(albedo=under.albedo * 0.8, roughness=0.5, metallic=under.metallic), mask=cut.smoothstep(0.35, 0.6), height=subtract(depth=0.00006)),
    layer("rust", surface(albedo=mix("#4a2513", "#8a4a20", fine), roughness=0.92), mask=red, height=keep()),
    layer("haze", surface(albedo=mix("#2a2118", "#4a3c2b", fine), roughness=0.7), mask=haze, height=keep()),
    layer("stain", surface(albedo=mix("#4f2a12", "#8a5226", fine), roughness=0.75), mask=clamp(runs_ * 1.3, 0, 1) * rust.smoothstep(0, 0.6) * 0.7, height=keep()),
    layer("grime", surface(albedo=mix("#1d1812", "#3a3126", fine), roughness=0.86), mask=grime, height=keep()),
    layer("dust", surface(albedo=mix("#8d877b", "#a19a8d", fine), roughness=0.97), mask=settle * 0.65, height=keep()),
])
