// masonry, pass 1 (lay): where every unit is and how it was cut, sharp-edged and still unworn.
// geo: r = its height in c, g = how far inside its outline (c), b = how soft it is, a = broken places.
// Mirror and full description: patina/tex/reference/masonry.py. gap, rounding and c arrive in texels.
// #include "lib/detail.wgsl"

struct Unit {
    id: u32,
    d: f32,          // texels inside the unit's outline (before the joint)
    small: f32,      // half its smaller side, texels
    q: vec2<f32>,    // -1..1 across the unit
    uv: vec2<f32>,
    back: f32,       // 1 = a small stone wedged in behind
};

struct Slot { i: i32, lo: f32, hi: f32, span: f32 };

// as in planks.wgsl: border k of a row of slots sits at k + 0.5 + a hashed offset (exact parts kept apart)
fn border_off(s: u32, k: i32, n: i32, row: u32, spread: f32) -> f32 {
    return (u01(hash2(s, u32(wrap_coord(k, n)), row)) - 0.5) * spread;
}

fn find_slot(x: f32, n: i32, s: u32, row: u32, spread: f32) -> Slot {
    let k0 = i32(floor(x));
    let c0 = x - (f32(k0) + 0.5);
    let e0 = border_off(s, k0, n, row, spread);
    if (c0 >= e0) {
        let e1 = border_off(s, k0 + 1, n, row, spread);
        return Slot(wrap_coord(k0 + 1, n), c0 - e0, (1.0 - c0) + e1, 1.0 + (e1 - e0));
    }
    let em = border_off(s, k0 - 1, n, row, spread);
    return Slot(wrap_coord(k0, n), (c0 + 1.0) - em, e0 - c0, 1.0 + (e0 - em));
}

fn sagging(s: u32, uv: vec2<f32>) -> f32 {
    return 0.32 * params.uneven / f32(params.count.y) * fr_noise2(hash_seed(s, 9u), uv, vec2<i32>(4, 3), 2, 0.5, f32(ctx.size.x));
}

// courses rise and sag a little over a few units. The units are stiff: each lies as high as the course does in its middle, and none is bent
fn coursed(s: u32, uv0: vec2<f32>) -> Unit {
    let sag = sagging(s, uv0);
    let uv = vec2<f32>(uv0.x, uv0.y + sag);
    let cx = params.count.x;
    let cy = params.count.y;
    let sw = f32(ctx.size.x) / f32(cx);
    let sh = f32(ctx.size.y) / f32(cy);
    let org = params.origin;
    let r = find_slot(uv.y * f32(cy) - org + 0.5, cy, hash_seed(s, 1u), 0u, params.course_var);
    let shift = org - 0.5 + params.row_offset * (f32(r.i & 1) - 0.5);
    let c = find_slot(uv.x * f32(cx) - shift, cx, hash_seed(s, 2u), u32(r.i), params.length_var);
    let id = 1u + u32(r.i) * u32(cx) + u32(c.i);
    var a = vec2<f32>(0.5 * (c.lo - c.hi) * sw, 0.5 * (r.lo - r.hi) * sh);
    let middle = uv0 - a / vec2<f32>(ctx.size);
    a.y = a.y + (sagging(s, middle - floor(middle)) - sag) * f32(ctx.size.y);
    let b = vec2<f32>(0.5 * c.span * sw, 0.5 * r.span * sh);
    let k = hash_seed(s, 3u);
    let un = params.uneven;
    let lim = min(b.x, b.y) * 0.22 * un;
    let l = lim * u01(hash2(k, id, 0u)) * u01(hash2(k, id, 8u));
    let rr = lim * u01(hash2(k, id, 1u)) * u01(hash2(k, id, 9u));
    let t = lim * u01(hash2(k, id, 2u)) * u01(hash2(k, id, 10u));
    let bb = lim * u01(hash2(k, id, 3u)) * u01(hash2(k, id, 11u));
    let ang = (u01(hash2(k, id, 4u)) - 0.5) * 0.11 * un * min(1.0, 2.2 * b.y / b.x);
    let o = vec2<f32>(a.x - 0.5 * (l - rr), a.y - 0.5 * (t - bb));
    let q = vec2<f32>(o.x + ang * o.y, o.y - ang * o.x);
    let e = vec2<f32>(b.x - 0.5 * (l + rr), b.y - 0.5 * (t + bb));
    // every corner broken its own way: most a little, a few a lot. The joint is cut off all round afterwards, so half of it comes on top
    let corner = 20u + select(0u, 1u, q.x > 0.0) + select(0u, 2u, q.y > 0.0);
    let small = min(e.x, e.y);
    let u = u01(hash2(k, id, corner + 4u));
    let rad = min(0.5 * params.gap + params.rounding * (0.5 + u01(hash2(k, id, corner))) + small * 0.85 * params.wear * u * u * u * u * u,
                  small * 0.9);
    let d = abs(q) - (e - rad);
    let inside = rad - length(max(d, vec2<f32>(0.0))) - min(max(d.x, d.y), 0.0);
    return Unit(id, inside, small, q / b, vec2<f32>(c.lo / c.span, r.lo / r.span), 0.0);
}

// pieces that another node laid out: near = the nearest texel on a border, box = how far the piece reaches on each side
fn given(s: u32, at: vec2<i32>) -> Unit {
    let id = textureLoad(pieces, at, 0).r;
    let c = textureLoad(near, at, 0).xy;
    let n = vec2<i32>(ctx.size);
    var d = f32(n.x);
    if (c.x >= 0.0) { d = sqrt(f32(seed_d2(at, vec2<i32>(c), n))) + 0.5; }
    if (id == 0u) { return Unit(0u, -d, 1.0, vec2<f32>(0.0), vec2<f32>(0.0), 0.0); }
    let box = textureLoad(reach, at, 0);
    let size = box.xy + box.zw + 1.0;
    let b = 0.5 * size;
    let a = 0.5 * (box.xy - box.zw);
    let k = hash_seed(s, 3u);
    // set by hand like a brick of coursed(): a little short on some sides, a little askew
    let un = params.uneven;
    let lim = min(b.x, b.y) * 0.22 * un;
    let lo = lim * vec2<f32>(u01(hash2(k, id, 0u)) * u01(hash2(k, id, 8u)), u01(hash2(k, id, 2u)) * u01(hash2(k, id, 10u)));
    let hi = lim * vec2<f32>(u01(hash2(k, id, 1u)) * u01(hash2(k, id, 9u)), u01(hash2(k, id, 3u)) * u01(hash2(k, id, 11u)));
    let ang = (u01(hash2(k, id, 4u)) - 0.5) * 0.11 * un * min(1.0, 2.2 * b.y / b.x);
    let o = a - 0.5 * (lo - hi);
    let q = vec2<f32>(o.x + ang * o.y, o.y - ang * o.x);
    let r = b - 0.5 * (lo + hi);
    let corner = 20u + select(0u, 1u, q.x > 0.0) + select(0u, 2u, q.y > 0.0);
    let small = min(r.x, r.y);
    let u = u01(hash2(k, id, corner + 4u));
    let rad = min(0.5 * params.gap + params.rounding * (0.5 + u01(hash2(k, id, corner))) + small * 0.85 * params.wear * u * u * u * u * u, small * 0.9);
    let e = abs(q) - (r - rad);
    d = min(d, rad - length(max(e, vec2<f32>(0.0))) - min(max(e.x, e.y), 0.0));
    return Unit(id, d, small, q / b, (box.xy + 0.5) / size, 0.0);
}

struct Site { p: vec2<f32>, w: f32, id: u32 };

fn site(k: u32, count: vec2<i32>, cell: vec2<i32>, g: vec2<i32>, f: vec2<f32>, jit: f32) -> Site {
    let wx = u32(wrap_coord(cell.x + g.x, count.x));
    let wy = u32(wrap_coord(cell.y + g.y, count.y));
    let h = hash2(k, wx, wy);
    var stag = 0.0;
    if (count.y % 2 == 0) { stag = 0.5 * f32((cell.y + g.y) & 1); }
    let p = vec2<f32>(f32(g.x) + stag + 0.25 + (u01(hash2(h, 0u, 0u)) - 0.5) * jit - f.x,
                      f32(g.y) + 0.5 + (u01(hash2(h, 1u, 0u)) - 0.5) * jit - f.y);
    return Site(p, params.length_var * 0.55 * (u01(hash2(h, 2u, 0u)) - 0.35), 1u + wy * u32(count.x) + wx);
}

// one layer of field stones: the cells of a power diagram with rounded corners
fn stones(k: u32, uv: vec2<f32>, count: vec2<i32>, round: f32) -> Unit {
    let cell = vec2<f32>(f32(ctx.size.x) / f32(count.x), f32(ctx.size.y) / f32(count.y));
    let x = uv * vec2<f32>(count);
    let ic = floor(x);
    let f = x - ic;
    let i = vec2<i32>(ic);
    let jit = 0.62 + 0.3 * params.uneven;
    var best = Site(vec2<f32>(0.0), 0.0, 0u);
    var m0 = 1e9;
    for (var gy = -2; gy <= 2; gy++) {
        for (var gx = -2; gx <= 2; gx++) {
            let a = site(k, count, i, vec2<i32>(gx, gy), f, jit);
            let m = dot(a.p, a.p) - a.w;
            if (m < m0) { m0 = m; best = a; }
        }
    }
    let small = 0.42 * min(cell.x, cell.y);
    let kr = params.rounding + small * round;
    var d = 1e6;
    for (var gy = -2; gy <= 2; gy++) {
        for (var gx = -2; gx <= 2; gx++) {
            let a = site(k, count, i, vec2<i32>(gx, gy), f, jit);
            let e = a.p - best.p;
            if (dot(e, e) <= 1e-6) { continue; }
            let dist = 0.5 * ((dot(a.p, a.p) - a.w) - m0) / max(length(e / cell), 1e-6);
            let h = clamp(0.5 + 0.5 * (d - dist) / kr, 0.0, 1.0);       // smooth minimum: rounded corners
            d = d + (dist - d) * h - kr * h * (1.0 - h);
        }
    }
    d = d + 0.16 * kr;                                 // it pulls straight edges in a little too
    let q = clamp(-best.p * 1.6, vec2<f32>(-1.0), vec2<f32>(1.0));
    return Unit(best.id, d, small, q, 0.5 + 0.5 * q, 0.0);
}

// big stones, and small ones wedged into the gaps behind them
fn rubble(s: u32, uv: vec2<f32>) -> Unit {
    // lumpy outlines: the layout is pushed about by noise the size of half a stone
    let k = hash_seed(s, 4u);
    let push = vec2<f32>(fr_noise(hash_seed(s, 10u), uv, max(params.f, 4), 2, 0.4, f32(ctx.size.x)),
                         fr_noise(hash_seed(s, 11u), uv, max(params.f, 4), 2, 0.4, f32(ctx.size.x)));
    let at = uv + push * (0.15 + 0.30 * params.uneven) / f32(max(params.count.x, params.count.y));
    let a = stones(k, at, params.count, 0.55);
    if (a.d > 0.5 * params.gap) { return a; }
    var b = stones(hash_seed(s, 12u), at, params.count * 5 / 2, 0.3);
    b.d = min(b.d, -a.d + 0.2 * params.gap);           // behind the big ones
    b.id = b.id + u32(params.count.x * params.count.y);
    b.back = 1.0;
    if (b.d - 0.5 * params.gap < a.d - 0.5 * params.gap) { return a; }
    return b;
}

fn draw(key: u32, c: u32) -> f32 {
    return u01(hash2(key, c, 77u));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let s = hash_seed(ctx.seed, params.seed);
    var u: Unit;
    if (params.given == 1u) { u = given(s, vec2<i32>(gid.xy)); }
    else if (params.style == 0u) { u = coursed(s, uv); } else { u = rubble(s, uv); }
    let key = hash_seed(hash_seed(s, 5u), u.id);
    let f = params.f;
    let c = params.c;
    let wear = params.wear;
    let age = 1.65 * wear;
    let dense = draw(key, 14u) * draw(key, 14u);                // 0 = hard and closed, 1 = soft and open
    let along = fr_smooth(-0.10, 0.25, fr_noise(hash_seed(key, 42u), uv, f * 2, 2, 0.55, W));     // stretches of the edge that crumbled
    let chip = max(fr_noise(hash_seed(key, 43u), uv, f * 3, 4, 0.55, W) + 0.34 * (dt_flakes(hash_seed(key, 56u), uv, f * 9, 1.0, W) - 0.5)
                   - (0.42 - 0.30 * wear - 0.16 * draw(key, 18u) * draw(key, 18u)), 0.0);
    let stone = params.style == 1u;
    let bulge = fr_noise(hash_seed(key, 40u), uv, f, 2, 0.55, W) * select(0.05, 0.10 + 0.25 * params.uneven, stone);
    // torn, not wavy: angular pieces broken out, a few large and many small, and crumbs between them
    let bites = abs(fr_noise(hash_seed(key, 53u), uv, f * 5, 5, 0.55, W));
    let gone = dt_flakes(hash_seed(key, 54u), uv, f * 6, 7.0, W);
    var e = (u.d - 0.5 * params.gap) / c + bulge;
    if (stone) {
        e = e + (0.06 + 0.16 * age) * fr_noise(hash_seed(key, 41u), uv, f * 6, 8, 0.7, W)
            - (0.05 + (0.22 + 0.55 * along) * age) * bites
            - 0.4 * (3.0 * chip + age * (0.35 + 1.1 * draw(key, 36u)) * (2.0 * gone + 0.40 * dt_flakes(hash_seed(key, 55u), uv, f * 13, 3.0, W)));
    } else {
        // a brick was pressed or cut: its edge is a straight line with the grit of the clay in it. What is missing broke off in single
        // places, with whole edge between them; only a ruin crumbles all along
        let ruin = fr_smooth(0.5, 1.0, wear);
        let place = fr_noise(hash_seed(key, 57u), uv, f * 2, 2, 0.5, W) + 0.16 * draw(key, 36u) - 0.42 + 0.30 * wear;
        let single = fr_smooth(0.0, 0.05, place) * (0.35 + 1.1 * draw(key, 37u));
        e = e + (0.10 + 0.10 * age) * fr_noise(hash_seed(key, 41u), uv, f * 24, 5, 0.65, W)
            - single * (0.45 + 1.6 * bites + 2.2 * fr_noise(hash_seed(key, 58u), uv, f * 5, 6, 0.6, W))
            - ruin * (0.35 * along * bites + 1.0 * chip + 0.8 * gone);
    }
    let mott = fr_noise(hash_seed(key, 3u), uv, f, 5, 0.6, W);
    var spall = fr_smooth(0.0, 0.08, fr_noise(hash_seed(key, 44u), uv, f, 6, 0.52, W) * 1.3 + mott * 0.5
                          + (u.q.x * (draw(key, 5u) - 0.5) + u.q.y * (draw(key, 6u) - 0.5)) * 1.1 - (0.55 - 0.65 * wear * draw(key, 7u)));
    if (draw(key, 8u) >= 0.03 + 0.17 * wear) { spall = 0.0; }
    var deep = 0.0;                                             // a few units lie well back
    if (draw(key, 19u) < 0.16) { deep = 0.5 + draw(key, 20u); }
    // the fired or dressed skin comes off in patches with a crisp border; the core below is lower and rough. On some
    // units it is all there, on some all gone; it goes first along the edges. The border is a soft step or a crisp one
    let bare = fr_smooth(0.0, 0.03 + 0.15 * draw(key, 31u), fr_noise(hash_seed(key, 60u), uv, f, 6, 0.55, W)
                         + age * 0.36 * draw(key, 24u) * draw(key, 24u) - 0.30 + 0.25 * wear * exp(-max(e, 0.0)));
    var face = params.height_var / 0.3 * (-0.28 * draw(key, 9u) - 0.32 * deep) - bare * (0.05 + 0.12 * draw(key, 25u))
               + params.uneven * 0.22 * ((draw(key, 10u) - 0.5) * u.q.x + (draw(key, 11u) - 0.5) * u.q.y) + 0.14 * mott
               - spall * (0.12 + 0.30 * draw(key, 12u) + 1.3 * fr_noise(hash_seed(key, 49u), uv, f * 2, 4, 0.6, W)) - u.back;
    if (params.has_back == 1u) { face = face - 5.0 * textureLoad(behind, vec2<i32>(gid.xy), 0).r; }
    if (params.style == 1u) {                                   // field stones: a dome
        let t = 1.0 - clamp(e * c / (0.75 * u.small * (0.7 + 0.6 * draw(key, 17u))), 0.0, 1.0);
        face = face - 0.32 * u.small / c * t * t * t;
    }
    // broad gentle dips, and flakes off the arris: thin at their inner rim, deeper towards the edge
    let dip = max(fr_noise(hash_seed(key, 45u), uv, f * 2, 3, 0.5, W) - 0.02, 0.0) * (0.4 + wear) * (0.4 + 1.2 * draw(key, 22u));
    let a1 = fr_noise(hash_seed(key, 46u), uv, f * 3, 5, 0.5, W) + 0.72 * wear * draw(key, 23u) - 0.25 - 0.28 * max(e, 0.0);
    let flaked = fr_smooth(0.0, 0.08, a1);
    face = face - 1.1 * dip - flaked * (0.05 + min(1.1 * max(a1, 0.0), 0.45));
    // the arris is never a knife edge: rubbed round in some stretches, still quite sharp in others
    face = face - (0.05 + 0.14 * along) * (1.0 - fr_smooth(0.0, 0.08 + 0.27 * along, e));
    let cut = select(face - 1.8, face, e > 0.0);
    let soft = (0.15 + along) * clamp(0.12 + age * (0.5 * dense + 1.6 * fr_noise(hash_seed(key, 50u), uv, f * 2, 3, 0.6, W)
                                   + 0.7 * fr_noise(hash_seed(key, 51u), uv, f * 4, 4, 0.7, W)), 0.0, 3.0);
    let broken = clamp(chip * 14.0 + 1.5 * age * gone, 0.0, 1.0) * (1.0 - clamp(e, 0.0, 1.0));
    let p = vec2<i32>(gid.xy);
    textureStore(out_geo, p, vec4<f32>(cut, e, soft, max(max(broken, flaked), max(spall, bare))));
    textureStore(out_id, p, vec4<u32>(u.id, 0u, 0u, 0u));
    textureStore(out_uv, p, vec4<f32>(u.uv, 0.0, 0.0));
}
