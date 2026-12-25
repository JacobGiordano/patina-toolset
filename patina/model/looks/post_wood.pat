# A peeled softwood fence post, decades outdoors: silver-grey fibres in bundles, long drying checks, knots with the grain flowing round them, dark mould, a little honey brown where fibres broke off.
# Across: once round the post (45 cm, repeats). Down: 90 cm along the grain, repeats.
@pixel(units=45, out="fibre hair check deep grey mould step kd")
def post(x, y):
    kd, kr = 9, 0
    ks = [(7.0, 9.0, 1.5), (29.0, 24.0, 1.1), (18.5, 38.0, 1.8)]
    push = 0
    for q in range(3):
        dx = x - ks[q][0]
        dy = (y - ks[q][1]) * 2
        r = sqrt(dx * dx + dy * dy * 0.7) / ks[q][2]
        push += dx * 0.55 * exp(0 - r * r * 0.35) * (1 - exp(0 - r * r * 3))
        if r < kd:
            kd = r
    wx = x - push + 0.9 * fbm(x, y, 5, 9, 1, 3) + 0.14 * fbm(x, y, 1.0, 3, 2, 4)
    bundle = fbm(wx, y, 1.6, 15, 3, 4, 0.55)
    fibre = 1 - 2 * abs(fbm(wx, y, 0.42, 7.5, 4, 5, 0.62))
    hair = fbm(wx, y, 0.12, 2.0, 5, 4, 0.7)
    a = abs(fbm(wx, y, 3.6, 22, 6, 3, 0.45))
    check = (1 - smoothstep(a, 0.006, 0.03)) * smoothstep(noise(x, y, 5, 11, 7), 0.42, 0.62) * smoothstep(kd, 1.0, 1.6)
    deep = 1 - smoothstep(a, 0.03, 0.16)
    grey = fbm(wx, y, 4.5, 9, 8, 5, 0.6)
    mould = smoothstep(fbm(wx, y, 1.4, 4, 9, 6, 0.68), 0.12, 0.38)
    step = floor(5 * (bundle + 0.5) + 0.6 * fbm(wx, y, 0.7, 2.2, 10, 5, 0.7)) / 5
    knot = 1 - smoothstep(kd + 0.12 * fbm(x, y, 0.9, 0.5, 12, 3), 0.62, 0.85)
    ring = 0.5 + 0.5 * sin(26 * kd + 3 * fbm(x, y, 1.0, 0.5, 13, 3))
    return fibre, hair, check, deep, grey, mould, step, knot * (0.6 + 0.4 * ring)          # knot and its rings in one: 0 outside, 0.6 to 1 inside

t = post()
knot = t.kd.smoothstep(0.1, 0.5)
ring = t.kd.levels(0.6, 1.0)
g = fine_detail(size=0.010, specks=0.5, pits=0.25, vary=0.8, seed=4)
d = fine_detail(size=0.004, specks=0.6, pits=0.3, vary=0.8, seed=5)
h = 0.34 + 0.24 * t.step + 0.20 * t.fibre + 0.11 * t.hair - 0.60 * t.check + 0.04 * g.height + 0.02 * d.height + 0.12 * knot * (0.4 + 0.6 * ring)
honey = mix("#75604a", "#937c61", (0.5 + t.hair).clamp(0, 1))
silver = mix("#766f63", "#a0978a", (0.1 + 0.9 * t.fibre).clamp(0, 1))
wood = mix(honey, silver, (0.70 + 1.1 * t.grey - 0.30 * t.deep).clamp(0.10, 0.97))
wood = wood * (0.70 + 0.34 * t.fibre + 0.24 * t.hair) * (0.76 + 0.48 * g.tone) * (0.80 + 0.40 * d.tone)

material(relief=0.0045, tile_size=0.45,
    base=surface(albedo=wood, roughness=0.86 + 0.1 * d.tint, metallic=0, height=h),
    layers=[
        layer("mould", surface(albedo="#46433b", roughness=0.95), mask=0.45 * t.mould),
        layer("knot", surface(albedo=mix("#4d3d2f", "#75614b", ring) * (0.8 + 0.4 * g.tone), roughness=0.88), mask=0.85 * knot),
        layer("check", surface(albedo=mix("#4a3f34", "#64574a", d.tone), roughness=0.97), mask=0.75 * t.check),
    ])
