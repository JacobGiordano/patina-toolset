# Bare old boards: the grain bends round the knots, drying cracks run along it, splinters are gone from the edges, sun and rain have made it grey.
# for:     bare wood: weathered boards, planks, fences, decks, barn walls, crates, beams (with paint on it: painted_boards)
# measure: --rows dark --uncut --spots dark
# change:  knots (take out what is no knot, add your own; lengths count in boards: 20 = one board wide), grey (0 = brown wood, 1 = silver grey), brown, cracks, worn (edges), gap (depth of the seams)
# change:  boards that end inside the picture: measure without --uncut. Upright boards are laid down to measure them and turned back in the last lines
use("boards.measured.pat")

grey   = 0.6
brown  = 0.45                                                          # how far the colour of wood shows in streaks, 1 = strong
cracks = 1.0
worn   = 1.0                                                           # splinters gone from the edges
gap    = 3.0                                                           # a board is 20 wide in this measure
nails  = []                                                            # (x, y) in pixels of the original, e.g. [(10, 12), (15, 12)]
level  = rgb(1, 1, 1)                                                  # brightness and tint of the whole: patina start sets it from the original
wide   = 20 / m_piece_size                                             # the width of the picture when a board is 20 wide: every length below counts in it
k      = wide / m_units
boards = [(x0 * k, y0 * k, x1 * k, y1 * k) for x0, y0, x1, y1, r, g, b in m_boxes]
knots  = [(x * wide, y * wide) for x, y in m_spot_at[:20]]
heads  = [(x * k, y * k) for x, y in nails]

@pixel(units=wide, out="height id tone sun edge iron")
def wood(x, y):                                                        # x along the grain, y across it
    yy = y + 0.22 * fbm(x, y, 9, 3, 3, 4)
    edge, me, v, half = -99, 0, 0, 1
    for i, (x0, y0, x1, y1) in enumerate(boards):
        px, py = x - (x0 + x1) / 2, yy - (y0 + y1) / 2
        px -= wide * round(px / wide)
        py -= wide * round(py / wide)
        e = min((x1 - x0) / 2 - abs(px), (y1 - y0) / 2 - abs(py))
        if e > edge:
            edge, me, v, half = e, i, py, (y1 - y0) / 2
    s = 11 * me + 2
    q = v + 0.55 * fbm(x, y, 55, 9, s, 3) + 0.1 * noise(x, y, 14, 2.5, s + 1)
    # knots push the grain aside
    knot, ring, core = 0, 0, 0
    for i, (kx, ky) in enumerate(knots):
        dx, dy = x - kx, y - ky
        dx -= wide * round(dx / wide)
        dy -= wide * round(dy / wide)
        if abs(dx) < 16 and abs(dy) < 9:
            a, c, lean = 0.9 + 1.3 * rnd(i, 1, 7), 1.1 + 1.8 * rnd(i, 2, 7), 0.9 * (rnd(i, 3, 7) - 0.5)
            r = length((dx + lean * dy) / c, (dy - lean * dx) / a) + 0.28 * fbm(x, y, 1.1, 1.1, 90 + i, 4)
            on = 1 - smoothstep(r, 0.65, 1.1)
            knot, core = max(knot, on), max(core, on * max(0, sin(11 * r + 2 * noise(x, y, 1, 1, 7))))
            ring = max(ring, (1 - smoothstep(r, 0.9, 2.3)) * (1 - on))
            q -= clamp(dy / (0.8 * a), -1, 1) * 1.1 * a * exp(-dy * dy / (3 * a * a + 2) - dx * dx / (14 * c * c + 8))
    # growth rings: the hard late wood stands up, their distance changes across the board
    f = q / 1.25 + 1.1 * fbm(x, q, 160, 5, s + 3, 3) + 9 * rnd(me, 1, 3)
    f -= floor(f)
    late = smoothstep(f, 0.45, 0.8) * (1 - smoothstep(f, 0.8, 1)) * (0.35 + 0.65 * smoothstep(fbm(x, q, 30, 3, s + 4, 3), -0.35, 0.35))
    fibre = 0.42 * fbm(x, q, 26, 0.45, s + 5, 3, 0.65) + 0.28 * noise(x, q, 4, 0.14, s + 6) + 0.18 * noise(x, q, 0.8, 0.09, s + 7)
    # drying cracks, long ones and hair cracks
    long = noise(x, q, 34, 1.1, s + 8) + 0.08 * noise(x, q, 6, 0.5, s + 9)
    long = (1 - smoothstep(abs(long), 0.02, 0.11)) * smoothstep(fbm(x, y, 28, 5, s + 10, 3), 0.44 - 0.3 * cracks, 0.64 - 0.3 * cracks)
    hair = (1 - smoothstep(abs(noise(x, q, 9, 0.4, s + 12)), 0, 0.1)) * smoothstep(noise(x, y, 8, 2, s + 13), 0.3, 0.7) * min(cracks, 1)
    run = 0
    for i, (kx, ky) in enumerate(knots):                               # a split across most knots
        d, t = line(x + 0.6 * fbm(x, y, 5, 5, 140 + i, 3), y + 0.7 * fbm(x, y, 5, 5, 150 + i, 3), kx - 1.5, ky - 1.2 * (rnd(i, 5, 7) - 0.5), kx + 4 * rnd(i, 4, 7), ky + 5 * (rnd(i, 5, 7) - 0.5))
        run = max(run, 1 - smoothstep(d + 0.25 * fbm(x, y, 0.7, 1.5, 130 + i, 3), 0, 0.2 + 1.8 * t * (1 - t)))
    crack = max(long, 0.9 * run * min(cracks, 1))
    e = edge - 0.12 - 0.66 * worn * max(0, fbm(x, y, 9, 1.2, s + 14, 4))
    face = smoothstep(e, -0.08, 0.12)
    ease = smoothstep(e, 0, 0.9 + 0.8 * max(0, noise(x, y, 14, 2, s + 15)))
    # sun, water, dirt in the pores, marks of the saw
    silver = smoothstep(fbm(x, q, 22, 5, s + 17, 5, 0.65) + 0.5 * fbm(x, y, 4, 1.6, s + 18, 4), -0.15, 0.45)
    brown = smoothstep(fbm(x, q, 40, 3.5, s + 19, 4), 0.05, 0.4)
    fleck = smoothstep(fbm(x, y, 2.2, 0.7, s + 23, 3), 0.28, 0.5) * smoothstep(fbm(x, y, 14, 6, s + 24, 3), 0, 0.3)
    saw = smoothstep(noise(x + 0.22 * y + 0.6 * noise(x, y, 4, 4, 58), y, 0.55, 5, s + 21), 0.35, 0.7) * smoothstep(fbm(x, y, 9, 7, s + 22, 3), 0.15, 0.4)
    grit = smoothstep(noise(x, y, 0.3, 0.16, 61), 0.45, 0.75) * smoothstep(fbm(x, y, 9, 4, 62, 3), 0, 0.3)
    tone = (0.82 + 0.22 * silver - 0.22 * brown + 0.3 * late + 0.3 * fibre) * (1 + 0.3 * fleck) * (1 + 0.06 * saw) * (1 - 0.12 * grit) * (1 - 0.14 * hair - 0.2 * ring)
    tone *= 1 + 0.45 * (1 - ease) * smoothstep(fbm(x, y, 7, 2, s + 16, 4), -0.3, 0.25)            # fresh wood where splinters broke off
    tone = mix(tone, 0.3 + 0.24 * core * smoothstep(knot, 0.3, 1) + 0.12 * fibre, knot) * (1 - 0.62 * crack)
    h = 0.7 * (rnd(me, 2, 9) - 0.5) + 0.45 * (rnd(me, 3, 9) - 0.5) * v / half + 0.25 * fbm(x, y, 50, 12, s + 20, 3)
    h += 0.05 * saw + 0.22 * late + 0.11 * fibre - 0.75 * crack - 0.1 * hair + 0.18 * knot - 0.08 * core - 0.45 * (1 - ease)
    # nails: sunk in, with a little rust below them
    nail, rust = 0, 0
    for i, (nx, ny) in enumerate(heads):
        dx, dy = x - nx, y - ny
        dx -= wide * round(dx / wide)
        dy -= wide * round(dy / wide)
        d = length(dx, dy) + 0.12 * noise(x, y, 0.35, 0.35, 70 + i)
        nail = max(nail, 1 - smoothstep(d, 0.55, 0.65))
        rust = max(rust, 1 - smoothstep(d + 0.7 * fbm(x, y, 2, 1, 95 + i, 3), 0.6, 1.8))
        h -= 0.3 * (1 - smoothstep(d, 0.6, 1.3))
    return mix(-gap, mix(h, 0.3, nail), face), me + 1, tone, silver - brown - 0.4 * knot, 1 - face, max(nail, 0.5 * rust) * face

w = wood()
d = fine_detail(size=0.08 * m_piece_size, specks=0.7, pits=0.4, vary=0.8, seed=3)
old  = mix(m_piece_color, m_pieces.color, 0.4 * m_pieces.mask)         # the colour of the original there; brown where water stood, grey where the sun did its work
tint = mix("#ffffff", "#ffe6d3", brown * (-w.sun).clamp(0, 1)) * mix("#ffe9d2", "#f6f9ff", (grey * (1 + 0.5 * w.sun)).clamp(0, 1) ** brown)
skin = old * tint * w.tone.pow(1.5) * 1.35 * (0.5 + d.tone)
skin = mix(skin, m_joint_color * 0.45 * (0.5 + d.tone), w.edge)
skin = mix(mix(skin, skin * "#a8705a", (1.4 * w.iron).clamp(0, 0.7)), "#4a3a32" * (0.5 + d.tone), w.iron.smoothstep(0.55, 0.8))
def up(x):                                                             # upright boards: back to how the original stands
    return rotate90(x, turns=m_turns)

material(relief=1 / wide, tile="x", tile_size=1.2, base=surface(albedo=up(skin * level), metallic=0,
    roughness=up(0.88 - 0.04 * w.sun + 0.06 * (d.tint - 0.5) - 0.3 * w.iron.smoothstep(0.55, 0.8)), height=up(w.height + 0.07 * d.height)))
