# The sawn end of the same post: year rings, open cracks that run out from the heart, saw marks almost weathered away. 15 cm across, the heart near the middle.
@pixel(units=15, out="ring crack dirt far rough")
def cut(x, y):
    dx = x - 7.2 + 0.25 * fbm(x, y, 4, 4, 1, 3)
    dy = y - 7.8 + 0.25 * fbm(x, y, 4, 4, 2, 3)
    r = sqrt(dx * dx + dy * dy)
    w = r + 0.22 * fbm(x, y, 3, 3, 3, 4)
    ring = fract(w * 2.3)
    crack = 0
    n = 0.35 * fbm(x, y, 1.6, 1.6, 4, 4)
    dirs = [(0.95, 0.31, 6.6), (-0.60, 0.80, 7.0), (-0.42, -0.91, 5.2), (0.50, -0.87, 3.4), (-0.99, -0.10, 2.8)]
    for q in range(5):
        along = dx * dirs[q][0] + dy * dirs[q][1]
        off = abs(dx * dirs[q][1] - dy * dirs[q][0] + n)
        wide = 0.05 + 0.030 * along
        if along > 0:
            crack = max(crack, (1 - smoothstep(off, wide * 0.5, wide * 1.6)) * (1 - smoothstep(along, dirs[q][2] - 1.5, dirs[q][2])))
    return ring, crack, fbm(x, y, 2.5, 2.5, 6, 5, 0.6), r, fbm(x, y, 0.35, 0.35, 7, 4, 0.7)

c = cut()
g = fine_detail(size=0.012, specks=0.6, pits=0.5, vary=0.8, seed=4)
late = c.ring.smoothstep(0.55, 0.92) * (1 - c.ring.smoothstep(0.94, 1.0))
wood = mix("#8f887b", "#5f574b", 0.7 * late) * (0.74 + 0.52 * g.tone) * (0.9 + 0.5 * c.rough)
material(relief=0.004, tile_size=0.15, base=surface(albedo=mix(wood, "#4b473e", (0.35 + 1.2 * c.dirt).clamp(0, 0.6)), roughness=0.92, metallic=0, height=0.6 + 0.16 * late - 0.55 * c.crack + 0.12 * c.rough + 0.06 * g.height),
    layers=[layer("crack", surface(albedo="#41382e", roughness=0.97), mask=0.85 * c.crack)])
