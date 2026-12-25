# Fresh snow, 50 cm across, crystal by crystal: smooth and soft from afar, close up ice needles and frost that lie across each other; dimples, glitter
@helper
def puffs(x, y, n, seed):                                                  # soft pillows, n across, melted into each other
    sum = 0
    for j in range(-1, 2):
        for i in range(-1, 2):
            cx = floor(x * n / 500) + i
            cy = floor(y * n / 500) + j
            kx = cx - n * floor(cx / n)
            ky = cy - n * floor(cy / n)
            r  = 0.6 + 0.4 * rnd(kx, ky, seed + 2)
            dx = (x * n / 500 - cx - rnd(kx, ky, seed)) / r
            dy = (y * n / 500 - cy - rnd(kx, ky, seed + 1)) / r
            sum = sum + exp(5 * r * max(0, 1 - dx * dx - dy * dy) ** 1.5)
    return log(sum / 9) / 5

@helper
def needles(x, y, n, wide, thick, seed):                                   # needles that lie across each other: height of the top one, its number
    top = -9
    who = 0
    s   = 500 / n
    for j in range(-1, 2):
        for i in range(-1, 2):
            for k in range(2):
                cx = floor(x / s) + i
                cy = floor(y / s) + j
                kx = cx - n * floor(cx / n) + 0.0
                ky = cy - n * floor(cy / n) + 1000 * k
                a  = 6.2832 * rnd(kx, ky, seed)
                l  = s * (0.22 + 0.55 * rnd(kx, ky, seed + 1) ** 1.6)
                dx = x - (cx + rnd(kx, ky, seed + 2)) * s
                dy = y - (cy + rnd(kx, ky, seed + 3)) * s
                t  = (dx * cos(a) + dy * sin(a)) / l
                q  = (dy * cos(a) - dx * sin(a)) / (wide * (0.6 + 0.8 * rnd(kx, ky, seed + 4)))
                in_ = (1 - abs(t)) * l / wide
                m  = smoothstep(min(in_, (1 - abs(q)) * 1.5), 0, 0.8)
                h  = thick * (rnd(kx, ky, seed + 5) + 0.7 * (rnd(kx, ky, seed + 6) - 0.5) * t) + wide * (0.5 - 0.5 * q * q)
                h  = mix(-9, h, step(0.01, m)) - (1 - m) * wide
                if h > top:
                    top = h
                    who = rnd(kx, ky, seed + 7)
    return top, who

@helper
def balls(x, y, n, share, seed):                                    # small lumps of frost
    top = 0
    s   = 500 / n
    for j in range(-1, 2):
        for i in range(-1, 2):
            cx = floor(x / s) + i
            cy = floor(y / s) + j
            kx = cx - n * floor(cx / n)
            ky = cy - n * floor(cy / n)
            r  = s * (0.3 + 0.6 * rnd(kx, ky, seed + 2)) * (1 + 0.3 * fbm(x, y, 1.2, 1.2, seed, 3, 0.6))
            dx = (x - (cx + rnd(kx, ky, seed)) * s) / r
            dy = (y - (cy + rnd(kx, ky, seed + 1)) * s) / r
            d  = 1 - dx * dx - dy * dy
            if d > 0 and rnd(kx, ky, seed + 3) < share:
                top = max(top, r * d * (1.6 - 0.6 * d))
    return top

@helper
def flakes(x, y, n, share, seed):                                          # flat bits of ice that act as small mirrors: is one here, and which way it leans
    s   = 500 / n
    i   = floor(x / s)
    j   = floor(y / s)
    dx  = abs(x / s - i - 0.5)
    dy  = abs(y / s - j - 0.5)
    lit = step(rnd(i, j, seed), share) * step(max(dx, dx * 0.5 + dy * 0.866), 0.28 + 0.18 * rnd(i, j, seed + 3))
    far = 0.04 + 0.27 * rnd(i, j, seed + 4)                            # not steeper: one that leans far from the light would be a dark speck
    way = 6.2832 * rnd(i, j, seed + 1)
    return lit, far * cos(way), far * sin(way)

@pixel(units=500, out="height who ball deep flake lean_x lean_y")                        # millimetres
def heap(x, y):
    u     = x + 9 * fbm(x, y, 60, 60, 8, 3, 0.5)
    v     = y + 9 * fbm(x, y, 60, 60, 18, 3, 0.5)
    dip   = smoothstep(fbm(x, y, 130, 130, 31, 2, 0.35), 0.1, 0.85)         # where it sank in over something below
    loose = clamp(1.2 * dip + 0.5 * smoothstep(fbm(x, y, 70, 70, 3, 5, 0.6), 0.15, 0.6), 0, 1)
    bed   = 11 * fbm(x, y, 250, 250, 5, 2, 0.4) + 10 * puffs(u, v, 3, 10) - 4 * dip + 0.3 * fbm(x, y, 14, 14, 6, 3, 0.45)
    crumb = 0.35 * loose * balls(x, y, 97, 0.4, 170) + (0.3 + 0.4 * loose) * balls(x, y, 260, 0.4 + 0.3 * loose, 160)
    fluff = fbm(x, y, 5.5, 5.5, 41, 5, 0.62) + 0.6 * fbm(x, y, 2.2, 2.2, 43, 4, 0.6)                 # loose clumps, no two alike
    a, wa = needles(x, y, 310, 0.14, 0.8, 100)
    b, wb = needles(x, y, 250, 0.16, 0.9, 120)
    c, wc = needles(x, y, 170, 0.17, 1.1, 140)
    top   = -0.3 - 0.5 * loose + 0.5 * fluff
    who   = 0.3
    if a > top:
        top = a
        who = wa
    if b > top:
        top = b
        who = wb
    if c > top:
        top = c
        who = wc
    top   = top + 0.15 * fbm(x, y, 0.8, 0.8, 9, 3, 0.7)
    p, px, py = flakes(u, v, 760, 0.09, 180)
    q, qx, qy = flakes(v, u, 1390, 0.2, 190)
    m     = max(p, q)
    return bed + (0.05 + 0.1 * loose) * crumb + (0.16 + 0.3 * loose) * fluff + (0.035 + 0.055 * loose) * top * (1 - 0.7 * m), mix(who, 0.8, m), crumb, 0.7 * top + 0.5 * crumb + 0.7 * fluff - 0.45 * loose, m, mix(q * qx, px, p), mix(q * qy, py, p)
s     = heap()
gap   = s.deep.smoothstep(0.95, -0.9)                                      # how far down between the crystals
frost = 0.945 + 0.03 * s.who + 0.05 * s.ball.smoothstep(0, 0.4)              # every crystal lets through a little more or less
white = mix("#f2f3f5", "#a9b4c8", (0.55 * gap.pow(1.6)).clamp(0, 0.7)) * frost
shine = max(s.flake, 0.6 * s.who.smoothstep(0.85, 0.9) * (1 - 0.7 * gap))
material(relief=0.06, tile_size=0.5, layers=[], base=surface(albedo=white.clamp(0, 0.87), roughness=mix(0.66, 0.04, shine), metallic=0, detail=vec2(s.lean_x / 0.06, s.lean_y / 0.06), height=s.height / 30))
