# Weathered wooden shingles in courses: every shingle where the original has it, split, frayed and worn, each course lying on the next one.
# for:     shingles, shakes, a wooden roof or wall cladding in overlapping rows
# measure: --rows dark
# change:  light joints: measure with --rows light; rows found wrong: --joint and --area
# change:  worn (0.3 = sound wood, 1.5 = rotten and frayed), split_ (drying cracks from the lower end up), broken (corners knocked off), gaps (how open the joints are)
# change:  lichen and lichen_at (pale crusts on chosen shingles), fine (contrast of the fibres in the colour)
# change:  thick (how far each course stands out), dirt (dark wet dirt under the course above)
use("shingles.measured.pat")

worn   = 1.0
split_ = 1.0
broken = 1.0
gaps   = 1.0
thick  = 1.0
dirt   = 0.7
fine   = 1.0
lichen = 0.0                                                           # pale crusts, 1 = many. Only where the original has them:
lichen_at = 1                                                          # a mask. s.id in [52, 53, 54] takes single shingles, by the numbers in the picture patina measure draws
level  = rgb(1, 1, 1)                                                  # brightness and tint of the whole: patina start sets it from the original

U    = 8 / m_piece_size                                                # the function below counts in eighths of a shingle, so every size in it fits any picture
k    = U / m_units
rows = [(k * x0, k * y0, k * x1, k * y1) for x0, y0, x1, y1 in m_cells]
own  = [(r, g, b) for x0, y0, x1, y1, r, g, b in m_boxes]              # the colour of each shingle

@pixel(units=U, out="height id base_color tone edge low sway run")
def shingles(x, y):
    # 1. the shingle on top here: of those that reach down past this place, the one that ends first
    wx = x + 0.12 * fbm(x, y, 5, 9, 1, 3)
    d, me, lx, w, pitch = 999, 0, 0, 4, 9
    for i, (x0, y0, x1, y1) in enumerate(rows):
        hw = (x1 - x0) / 2
        px = wx - x0 - hw
        px -= units * round(px / units)                                # the short way round: a shingle may cross the border
        if abs(px) > hw:
            continue
        e = y1 - y
        e -= tall * floor((e + 3) / tall)
        # its lower end: slanted, frayed along the fibres, now and then a corner gone
        e += 0.7 * (rnd(i, 1, 11) - 0.5) + 0.06 * (rnd(i, 2, 11) - 0.5) * px + 0.22 * fbm(px, 0, 1.2, 1, 40 + i, 6, 0.72) - 0.6 * worn * smoothstep(noise(px, 0, 0.8, 1, 400 + i), 0.6, 0.8) * rnd(i, 3, 11)
        if rnd(i, 13, 11) < 0.16 * broken:
            side = sign(rnd(i, 14, 11) - 0.5)
            at = 0.25 + 0.45 * rnd(i, 16, 11)
            e -= (0.7 + 2 * rnd(i, 15, 11)) * smoothstep(side * px / hw + 0.12 * fbm(px, y, 0.8, 4, 44 + i, 4), at, at + 0.4)
        if 0 < e < d:
            d, me, lx, w, pitch = e, i, px, hw, y1 - y0
    n = 1000 + 7 * me
    t = clamp(1 - d / pitch, 0, 1.1)                                   # 0 under the course above, 1 at the lower end
    # 2. the joint beside it: each one opens differently, its edges are fibres
    j = me if lx < 0 else me + 1
    edge = w - abs(lx) - gaps * (0.08 + 0.4 * rnd(j, 4, 11) ** 2) + 0.14 * fbm(lx, y, 1.5, 7, n + 5, 5, 0.6) + 0.05 * fbm(lx, y, 0.2, 1.5, n + 6, 3)
    # 3. the split face: long ridges, torn layers, fibres, hairline cracks, drying cracks from the lower end up
    fx = lx + (0.1 + 0.35 * rnd(me, 10, 11)) * fbm(lx, y, 3, 14, n + 8, 3) + 0.05 * (rnd(me, 12, 11) - 0.5) * d
    raw = smoothstep(fbm(lx, y, 3, 6, n + 25, 5, 0.6) + 0.5 * (rnd(me, 9, 11) - 0.5) + 0.3 * (worn - 1), -0.25, 0.3)      # rough here, still smooth there
    broad = fbm(fx, y, 2.4, 20, n + 10, 3)
    ridge = abs(fbm(fx, y, 1.3, 42, n + 20, 4, 0.6)) * (0.25 + raw)
    layer_ = smoothstep(fbm(fx, y, 1.8, 9, n + 30, 6, 0.6), -0.02, 0.17)
    fib = fbm(fx, y, 0.34, 13, n + 40, 5, 0.72) * (0.35 + 0.8 * raw)
    thin = fbm(fx, y, 0.11, 1.8, n + 50, 4, 0.75) * (0.8 + 0.4 * raw)
    crumb = 0.75 * noise(0.8 * lx + 0.6 * y, 0.8 * y - 0.6 * lx, 0.15, 0.17, n + 55) * (0.4 + 0.6 * raw) + 0.22 * (rnd(floor(x / texel), floor(y / texel), 77) - 0.5) + 0.5 * fbm(fx, y, 0.16, 0.5, n + 59, 4, 0.8)
    hair = (1 - smoothstep(abs(noise(fx, y, 0.42, 5.5, n + 56)), 0.02, 0.13)) * smoothstep(noise(fx, y, 0.9, 3.2, n + 58) + 0.7 * raw, 0.25, 0.75)
    hair = max(hair, 0.6 * (1 - smoothstep(abs(noise(fx, y, 0.22, 2.4, n + 156)), 0.03, 0.2)) * smoothstep(noise(fx, y, 0.7, 1.7, n + 158) + 0.5 * raw, 0.2, 0.7))
    crack = 0
    for c in range(3):
        long = (14 * rnd(me, 60 + c, 11) * rnd(me, 70 + c, 11) + 0.6) * split_
        at = (rnd(me, 80 + c, 11) - 0.5) * 1.6 * w + 0.35 * fbm(3.1 * c, y, 1, 4, n + 60, 5, 0.6)
        wide = (0.05 + 0.16 * rnd(me, 90 + c, 11)) * clamp(1 - d / max(long, 0.01), 0, 1)
        if d < long:
            crack = max(crack, 1 - smoothstep(abs(lx - at), 0.4 * wide, wide + 0.02))
    # 4. form: a wedge, thin above and thick below, tilted and cupped, with the split face on it; the edges worn off
    h = thick * (0.7 + 1.1 * rnd(me, 5, 11)) * t + 0.55 * (rnd(me, 7, 11) - 0.5) * lx / w + 0.35 * (rnd(me, 8, 11) - 0.35) * (lx / w) ** 2 * t
    h += (0.5 + rnd(me, 6, 11)) * worn * (0.42 * broad + 0.55 * ridge + 0.24 * layer_ * (0.3 + 0.7 * raw) + 0.17 * fib) + 0.07 * thin + 0.035 * crumb - 0.13 * hair - 0.55 * crack
    rub = 0.1 + 0.3 * smoothstep(fbm(lx, y, 2, 3, n + 70, 4), -0.1, 0.5)
    h -= 0.35 * (1 - clamp(min(edge, d) / rub, 0, 1)) ** 2
    # 5. light and dark of the wood: fibres, cracks, pale worn ends, wet dirt in the corner under the course above
    tone = 1.02 + fine * (0.55 * fib + 0.45 * thin + 0.35 * broad + 0.35 * (ridge - 0.2) + 0.12 * (layer_ - 0.5) + 0.55 * fbm(fx, y, 0.8, 7, n + 112, 6, 0.78) + 0.16 * fbm(x, y, 5, 5, 111, 6, 0.7))
    tone *= (1 - 0.5 * hair) * (1 + 0.38 * crumb) * (1 - 0.8 * crack)
    tone *= 1 + 0.28 * (1 - smoothstep(d, 0.1, 1.1 + 0.8 * fbm(lx, y, 0.6, 2, n + 90, 4))) * smoothstep(fbm(lx, y, 1.6, 3, n + 91, 4), -0.25, 0.25)
    low = 1 - smoothstep(pitch - d + 0.5 * fbm(x, y, 1.5, 1.2, 95, 5, 0.65), 0.1, 1.5)
    if tone > 1.25:
        tone = 1.25 + 0.45 * (tone - 1.25)
    sway, run = clamp(fbm(fx, y, 0.7, 6, n + 81, 6, 0.75), -1, 1), clamp(fbm(fx, y, 0.7, 4.5, n + 80, 6, 0.75), -1, 1)      # where the measured colours are looked up: borders between light and dark run along the fibres
    if edge < 0:                                                       # down in the joint
        h = thick * t - 1 + max(2 * edge, -0.4) + 0.12 * fbm(x, y, 0.5, 0.8, 97, 5, 0.7)
        tone, low = 0.2 + 0.12 * fbm(x, y, 0.4, 0.6, 98, 4), 1
    return h, me + 1, (own[me][0], own[me][1], own[me][2]), tone, edge, low, sway, run

s     = shingles()
grit  = fine_detail(id=s.id, size=0.2 * m_piece_size, specks=0.5, pits=0.2, vary=0.6, seed=5)
h     = s.height + 0.05 * (grit.height - 0.5)
deep  = (h - h.blur(0.02 * m_piece_size)) * 2.2 + (h - h.blur(0.07 * m_piece_size)) * 0.5      # hollows between the fibres stay darker
light = grayscale(m_piece_color)
place = (light / light.blur(0.7 * m_piece_size)).warp(by=vec2(0.35 * s.sway, s.run), amount=0.6 * m_piece_size).clamp(0.45, 1.9)      # light and dark within a shingle, from the original
wood  = s.base_color * place * s.tone.pow(2.2) * (0.62 + 0.76 * grit.tone) * (1.08 + deep.clamp(-0.6, 0.35)) * (1 - dirt * s.low)

# lichen: pale crusts of many small patches, thick enough to hide the fibres
nap   = fbm(freq=64, octaves=6, gain=0.85, seed=24).levels(0.25, 0.75)
crust = max(colonies(density=0.75, size=0.14 * m_piece_size, seed=21).mask, 0.85 * colonies(density=0.6, size=0.32 * m_piece_size, seed=31).mask)
grown = crust * (1.5 * fbm(freq=16, octaves=5, gain=0.6, seed=22) - 0.25 + 0.2 * lichen).smoothstep(0.5, 0.64) * nap.smoothstep(0.18, 0.62) * lichen_at * min(1, 2 * lichen)
pale  = palette(colors=["#66706f", "#808a88", "#6f7262", "#545c58"], size=0.1 * m_piece_size, seed=23) * (0.25 + 0.6 * grit.tone + 0.95 * nap)

material(relief=1 / U, tile_size=3, base=surface(albedo=wood * level, roughness=0.8 + 0.14 * (grit.tone - 0.5) + 0.06 * s.low, metallic=0, height=h), layers=[
    layer("lichen", surface(albedo=pale * level, roughness=0.94, metallic=0, height=nap), mask=grown * (1 - s.low), height=add(thickness=0.05), small=True),
])
