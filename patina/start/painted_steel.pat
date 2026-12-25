# Painted steel plates with bolts: old paint that chips at the edges and round the bolts, rust with pits, rust water running down.
# for:     girders, panels, bridges, tanks, machine and container walls: painted steel with some rust
# measure: --spots light --level
# change:  FIRST plates and slots: read the corners off the original (enlarged) and write one line for each plate; without that there are only strips between the level lines
# change:  bolts: keep the numbers of the real ones (they are drawn in the measured picture); --spots dark for holes and dark rivets; bolt (radius), domed (1 = rivets)
# change:  metres (how wide the picture is in reality: chips, rust and scratches follow it), rust (0.5 = a little, 1.6 = badly rusted), runs, dirt (dark, in corners and recesses), scuffed (bare rubbed steel), chalky, scratched
use("painted_steel.measured.pat")

metres = 2.0
rust   = 1.0
runs   = 1.0
dirt   = 0.8
scuffed = 1.0
chalky = 1.0
scratched = 1.0
level  = rgb(1, 1, 1)                                                  # brightness and tint of the whole: patina start sets it from the original

# places in pixels of the original. A plate: left, top, right, bottom, how many mm it stands out (below 0: set back). Where plates overlap the higher one shows
cuts   = [-0.1, *m_level_at, 1.1]
plates = [(-9, m_units * a + 0.6, m_units + 9, m_units * b - 0.6, 10) for a, b in zip(cuts, cuts[1:])]
slots  = []                                                            # left, top, right, bottom: open gaps, cut through everything
bolts  = [(m_units * u, m_units * v) for u, v in m_spot_at]
bolt   = 0.017 * m_units                                               # radius of a bolt's head
bolt_tall = 1.0                                                        # 1.4 = the original shows the bolts taller than wide
domed  = 0                                                             # 0 = hexagon heads on washers, 1 = rivets

U  = 62.5 * metres                                                     # the functions below count in steps of 16 mm
mm = 16.0
k  = U / m_units
plate_ = [(k * a, k * b, k * c, k * d, h) for a, b, c, d, h in plates]
slot_  = [(k * a, k * b, k * c, k * d) for a, b, c, d in slots]
bolt_  = [(k * a, k * b) for a, b in bolts]
R      = mm * k * bolt                                                 # radius of a head in mm

@helper
def n(x, y, sx, sy, seed, octaves=4, gain=0.55):
    return 2.7 * fbm(x, y, sx, sy, seed, octaves, gain)

@pixel(units=U, out="height plate edge bolt chip")
def form(x, y, hurt):
    # rolled steel is straight, but eaten by rust: a long slow bow and small bites
    ragged = 0.04 * n(x, y, 2.9, 2.9, 11, 3) + 0.18 * min(0, n(x, y, 0.7, 0.7, 31) + 0.7)
    bow = 0.3 * noise(x, 0, 20, 1, 5)
    z, me, edge = -46 + 4 * n(x, y, 1.25, 1.25, 71), 0, 0
    for i, (x0, y0, x1, y1, up) in enumerate(plate_):
        d = mm * (min(x - x0, x1 - x, y + bow - y0, y1 - y - bow) + ragged)
        if d <= 0:
            continue
        top = up - 2.7 * max(0, 1 - d / 3) ** 2
        if top > z:
            z, me, edge = top, i + 1, d
    for x0, y0, x1, y1 in slot_:
        d = mm * (max(x0 - x, x - x1, y0 - y, y - y1) + ragged)
        if d < 0:
            z, me, edge = -46 + 4 * n(x, y, 1.25, 1.25, 71), 0, 0
        elif me > 0 and d < edge:
            edge = d
            z -= 2.7 * max(0, 1 - d / 3) ** 2
    if me > 0:
        z += 2.2 * n(x, y, 22, 17, 91, 2) * min(1, edge / 250)         # hammered and buckled a little
    # chips: in clusters, more at edges and bolts, ragged on several scales
    cl, md, fi = n(x + 9, y, 14, 11, 201, 3), n(x, y, 2.4, 2, 221, 5, 0.62), n(x, y, 0.43, 0.43, 241, 4, 0.7)
    chip = 0.74 * md + 0.17 * fi + 0.6 * cl - 1.5 + 0.8 * (rust - 1) + 0.9 * hurt + 0.6 * (1.5 * exp(-edge / 14) + 0.6 * exp(-edge / 50))
    on = 0
    for i, (bx, by) in enumerate(bolt_):
        px, py = mm * (x - bx), mm * (y - by) / bolt_tall
        r = hypot(px, py)
        if r > 6 * R or me == 0:
            continue
        chip += 0.95 * exp(-max(0, r - 1.2 * R) / (0.6 * R))
        wob = 1.3 * n(x, y, 0.67, 0.67, 101 + i, 3)
        if domed < 0.5:
            rim = 1.43 * R - r - 0.4 * wob                             # the washer
            if rim > 0 and on == 0:
                z += 6 - 1.4 * max(0, 4 - rim)
                on, edge = 0.5, rim
            turn = 6.2832 * rnd(i, 3, 5)
            hx = 0
            for s in range(3):
                hx = max(hx, abs(px * cos(turn + 1.0472 * s) + py * sin(turn + 1.0472 * s)))
            side = R - hx - 0.12 * wob
            if side > 0:
                z += min(0.86 * R - 0.8 * max(0, r - 0.83 * R) - 1.5 * (1 - smoothstep(side, 0, 3)), 7 * side)
                on, edge = 1, min(side, max(0, 1.1 * R - r))
        elif r < R - 0.4 * wob:
            z += 0.75 * R * sqrt(max(0, 1 - (r / R) ** 2)) - 0.3 * abs(wob)
            on, edge = 1, R - r
    if on > 0.4:
        chip = 0.5 * md + 0.4 * fi - 0.5
    return z, me, edge, on, chip

@pixel(units=U)
def washed(x, y):                                                      # rust water: runs down from every chip, each line its own length
    got = 0
    way = 0.35 * n(x, y, 2, 9, 452, 3)
    for i in range(1, 28):
        far = 0.045 * i * (i + 6)
        long = 6 + 26 * rnd(floor((x + way) / 0.3), 3, 9) ** 2
        if far < long:
            got = max(got, smoothstep(s.chip(x + way * far / (far + 4), y - far), 0, 0.5) * (1 - far / long))
    return got * smoothstep(n(x, y, 0.35, 12, 453, 3), -0.9, 0.8)

@pixel(units=U, out="color rough metal add")
def paint(x, y, skin, bare, low, run):
    h, c, edge, on = s.height, s.chip, s.edge, s.bolt
    big, mid, fin = n(x, y, 20, 12.5, 301), n(x, y, 3.6, 3, 321, 5, 0.65), n(x, y, 0.37, 0.37, 341, 4, 0.75)
    px, gr = rnd(floor(x / texel), floor(y / texel), 361) - 0.5, 2.7 * noise(x, y, 0.14, 0.14, 362)
    str_, scale = n(x, y, 0.9, 28, 381, 4, 0.7), n(x, y, 0.9, 0.9, 401, 5, 0.7)
    add = 0
    if s.plate == 0:                                                   # down in a gap
        f = 1 + 0.25 * mid + 0.15 * fin + 0.3 * px
        return (30 * f, 20 * f, 17 * f), 0.93, 0, 1.2 * fin + 0.4 * gr
    # the paint: the colour of the original here, cloudy, streaked, chalked
    tone = 1.03 + 0.055 * big + 0.075 * mid + 0.05 * fin + 0.06 * str_ + 0.11 * px + 0.05 * gr
    r, g, b = skin.r, skin.g, skin.b
    for bx, by in bolt_:                                               # the measured colours round a bolt are those of the bolt: take them from beside it
        f = 1 - smoothstep(mm * hypot(x - bx, (y - by) / bolt_tall) / R, 2.5, 4.5)
        if f > 0:
            r1, g1, b1 = skin(x - 5 * R / mm, y)
            r2, g2, b2 = skin(x + 5 * R / mm, y)
            r, g, b, bare = mix(r, (r1 + r2) / 2, f), mix(g, (g1 + g2) / 2, f), mix(b, (b1 + b2) / 2, f), bare * (1 - f)
    f = 0.5 * smoothstep(0.6 * mid - 0.5 * big + 0.5 * str_, 0.4, 1.6)                       # grimy places
    r, g, b = r * (1 - 0.3 * f), g * (1 - 0.28 * f), b * (1 - 0.27 * f)
    r, g, b, rough = r * tone, g * tone, b * tone, 0.66 + 0.05 * mid + 0.05 * fin + 0.1 * px
    grey = (r + g + b) / 3
    f = chalky * 0.3 * smoothstep(fin + 0.5 * mid + px, 0.9, 2.1)                            # pale dust in fine specks
    r, g, b = mix(r, 40 + 1.02 * r, f), mix(g, 40 + 1.02 * g, f), mix(b, 40 + 1.02 * b, f)
    co = 0.6 * n(x, y, 2.8, 3.3, 471, 6, 0.7) + 0.22 * str_ + 0.12 * fin
    f = min(1, chalky) * 0.7 * smoothstep(co + 0.2 * chalky - 0.62, 0, 0.1)                 # worn, paler and greyer coats, with an outline
    r, g, b, add = mix(r, 0.45 * r + 0.62 * grey + 8, f), mix(g, 0.45 * g + 0.62 * grey + 8, f), mix(b, 0.45 * b + 0.62 * grey + 8, f), 0.11 * fin + 0.07 * gr + 0.28 * mid - 0.7 * f
    f = 0.7 * smoothstep(-co - 0.68, 0, 0.1)                                                # and fresher ones
    r, g, b, add = r * (1 + 0.16 * f), g, b * (1 - 0.12 * f), add + 0.45 * f
    d, who = cells(x + 0.17 * fin, y + 0.17 * mid, 0.53, 421)                                # fine checking of old paint, in patches, and curled flakes beside the chips
    f = (1 - smoothstep(d, 0, 0.03)) * smoothstep(n(x, y, 7.7, 7.7, 431, 3) + 0.25 * (c + 0.6), 0.2, 1.3)
    add += 1.1 * who * smoothstep(c, -0.75, -0.05) - 0.9 * f
    f = (1 - 0.3 * f) * (1 + 0.09 * (who - 0.5) * smoothstep(c, -1.1, -0.2))
    r, g, b, metal = r * f, g * f, b * f, 0
    # bare grey steel where the original is pale and worn
    f = 0.8 * bare * smoothstep(0.6 * mid + 0.35 * fin + 2.2 * (bare - 0.45) + 1.3 * noise(x, y, 8, 0.5, 441), 0, 0.9)
    q = 1 + 0.06 * str_ + 0.12 * px + 0.07 * fin
    r, g, b, metal, rough, add = mix(r, 146 * q, f), mix(g, 130 * q, f), mix(b, 121 * q, f), 0.35 * f, rough - 0.08 * f, add - 0.5 * f
    # rust in the chips: scale and pits, a real step down from the film of paint; a stain creeps round it
    f = 0.8 * smoothstep(0.8 * fin - 0.5 * scale + px, 0.5, 1.7)
    q = smoothstep(scale, -0.7, 0.9)
    rr, rg, rb = mix(mix(96, 58, q), 142, f), mix(mix(56, 37, q), 82, f), mix(mix(41, 31, q), 54, f)
    q = 1 + 0.18 * px + 0.1 * gr
    rr, rg, rb = rr * q, rg * q, rb * q
    chip, deep, pit = smoothstep(c, 0, 0.09), smoothstep(c, 0.05, 0.8), smoothstep(-scale, 0.3, 1.4)
    add -= chip * (1.3 + 2 * deep * pit - 1.3 * scale * deep - 0.55 * fin)
    r, g, b, rough = mix(r, rr, 0.93 * chip), mix(g, rg, 0.93 * chip), mix(b, rb, 0.93 * chip), rough + 0.2 * chip
    f = 0.6 * smoothstep(c, -0.6, 0) * (1 - chip) * smoothstep(0.5 * mid + 0.6 * scale, -0.8, 1)
    r, g, b = mix(r, 104, f), mix(g, 58, f), mix(b, 42, f)
    f = 0.62 * runs * run * (1 - chip) * smoothstep(str_ + 0.4 * fin, -1.2, 1)
    r, g, b, rough = mix(r, 90, f), mix(g, 49, f), mix(b, 35, f), rough + 0.08 * f
    # rubbed edges: the paint gone, the steel shines a little
    if on == 0:
        f = min(1, 0.65 * scuffed) * (1 - smoothstep(edge + 1.6 * fin, 1.5, 7)) * smoothstep(mid + 0.5 * scale, -0.6, 0.6)
        r, g, b, metal, rough = mix(r, 0.3 * r + 108, f), mix(g, 0.3 * g + 88, f), mix(b, 0.3 * b + 80, f), max(metal, 0.4 * f), rough - 0.12 * f
    # a few long thin scratches down to the bare film
    u, v = 0.95 * x + 0.31 * y + 1.3 * noise(x, y, 20, 20, 481), 0.95 * y - 0.31 * x
    i = floor(u / 3.1)
    long = 4 + 9 * rnd(i, 6, 484)
    f = 0.6 * scratched * (1 - smoothstep(abs(u - 3.1 * i - 3.1 * (0.1 + 0.8 * rnd(i, 3, 482))), 0.02, 0.055)) * (1 - smoothstep(abs(v - tall * (1.3 * rnd(i, 5, 483) - 0.3)), 0.6 * long, long)) * smoothstep(fin + px, -0.9, 0.2)
    r, g, b, add = mix(r, 1.2 * r + 22, f), mix(g, 1.2 * g + 22, f), mix(b, 1.2 * b + 22, f), add - 0.6 * f
    f = clamp(dirt * low * (0.8 + 0.2 * fin + 0.2 * str_), 0, 0.95)                                    # dirt in the corners
    r, g, b = mix(r, 52, f), mix(g, 37, f), mix(b, 32, f)
    for i, (bx, by) in enumerate(bolt_):                                                     # water running off each bolt
        q = y - by
        if q < 0.5 * R / mm or on > 0 or abs(x - bx) > 2 * R / mm:
            continue
        long = (4 + 16 * rnd(i, 7, 5)) * R / mm
        w = R / mm * (1.3 * exp(-max(0, q - 1.5 * R / mm) * 0.35 * mm / R) + 0.36)
        p = x - bx + 0.9 * noise(0, y, 1, 8, 451 + i) + 0.12 * mid
        f = (1 - smoothstep(abs(p) + 0.28 * str_ * min(1, q / 5), 0.3 * w, w)) * clamp(1.35 * (1 - q / long), 0, 1) * (1.15 - 0.4 * smoothstep(q, 2.5 * R / mm, 6 * R / mm))
        f = min(1, runs) * 0.92 * clamp(f, 0, 1) * smoothstep(n(x, y, 0.38, 9, 461 + i, 4, 0.7) + 0.35 * fin + 1.1 * (1 - smoothstep(q, 1.5 * R / mm, 4 * R / mm)), -1.5, 0.5)
        q = smoothstep(q, 2 * R / mm, 5.5 * R / mm)
        r, g, b, rough = mix(r, mix(33, 72, q), f), mix(g, mix(23, 43, q), f), mix(b, mix(20, 34, q), f), rough + 0.1 * f
    if on > 0:                                                                               # the bolts: worn steel, rust in the pits and at the foot
        f = 0.75 * smoothstep(c - 0.1 + 0.5 * exp(-edge / 3), -0.2, 0.45)
        q = 1 + 0.08 * mid + 0.09 * fin + 0.14 * px
        r, g, b = 158 * q, 144 * q, 134 * q
        if on < 1:                                                                           # the washer is painted over and rusty
            f = 0.95 * smoothstep(c + 0.3 * scale, -1.5, -0.3)
            r, g, b, rr, rg, rb = 0.8 * skin.r, 0.8 * skin.g, 0.8 * skin.b, 0.72 * rr, 0.72 * rg, 0.72 * rb
        r, g, b, metal, rough, add = mix(r, rr, f), mix(g, rg, f), mix(b, rb, f), 0.75 * (1 - f), 0.48 + 0.38 * f + 0.08 * fin, 0.12 * fin - 1.1 * f * pit
    return (r, g, b), clamp(rough, 0.3, 1), clamp(metal, 0, 1), add

pale  = grayscale(m_under).smoothstep(0.08, 0.2)                       # what shows under the paint: pale = bare steel, dark = rust
s     = form(hurt=m_lost * (1 - 1.7 * pale))
cloud = fbm(freq=9, octaves=5, gain=0.65, seed=61)
skin  = m_skin.warp(amount=0.02, freq=11, octaves=5, seed=62)          # no soft blots: the borders between the measured colours get ragged
deep  = (s.height.blur(0.008) - s.height)
p     = paint(skin=skin, bare=(scuffed * m_lost * pale * 2.4).clamp(0, 1), low=(deep.smoothstep(2, 14) * (0.4 + cloud)).clamp(0, 1), run=washed())
material(relief=0.001 / metres, tile="none", tile_size=metres, base=surface(albedo=p.color * level, roughness=p.rough, metallic=p.metal, height=s.height + p.add))
