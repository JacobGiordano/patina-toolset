// bricks, pass 1: where every brick lies and what its face is like. Mirror and full description: patina/tex/reference/bricks.py.
// Lengths and heights in u = a seventh of a course, about 1 cm. dst: height, distance to the outline (inside > 0), shade, broken places;
// more: smoky core, bands, dark spots, holes; number: the brick, also in the joint beside it.
// #include "lib/detail.wgsl"

const FREE: vec2<i32> = vec2<i32>(16384, 16384);       // noise that belongs to a brick does not repeat with the tile

fn draw(key: u32, k: u32) -> f32 { return u01(hash2(key, k, 77u)); }

// fractal noise on the brick, about -1..1: features about size wide and tall (u); what is finer than a texel fades out
fn bn(key: u32, k: u32, l: vec2<f32>, size: vec2<f32>, octaves: i32, gain: f32, U: f32) -> f32 {
    let s = hash_seed(key, k);
    let q = l / size;
    var c = vec2<f32>(0.8 * q.x - 0.6 * q.y, 0.6 * q.x + 0.8 * q.y) + 9.0 * vec2<f32>(draw(s, 1u), draw(s, 2u));
    var cell = min(size.x, size.y) * U;
    var amp = 1.0; var out = 0.0; var total = 0.0;
    for (var o = 0; o < octaves; o++) {
        let w = clamp(2.0 - 2.0 / cell, 0.0, 1.0);
        if (w <= 0.0) { break; }
        out += amp * w * fr_perlin(hash_seed(s, u32(o)), c, FREE);
        total += amp; amp *= gain; cell *= 0.5;
        c = vec2<f32>(1.6 * c.x - 1.2 * c.y, 1.2 * c.x + 1.6 * c.y) + 0.37;
    }
    return 2.1 * out / max(total, 1e-6);
}

// broken clay: the lowest of many tilted hollows, meeting in sharp ridges. About 0..1
fn scoop(key: u32, k: u32, l: vec2<f32>, size: vec2<f32>) -> f32 {
    let s = hash_seed(key, k);
    let x = l / size + 9.0 * vec2<f32>(draw(s, 1u), draw(s, 2u));
    let i = vec2<i32>(floor(x)); let f = x - floor(x);
    var low = 9.0;
    for (var gy = -1; gy <= 1; gy++) { for (var gx = -1; gx <= 1; gx++) {
        let h = hash2(s, u32(wrap_coord(i.x + gx, FREE.x)), u32(wrap_coord(i.y + gy, FREE.y)));
        let d = f - vec2<f32>(f32(gx) + u01(hash2(h, 0u, 0u)), f32(gy) + u01(hash2(h, 1u, 0u)));
        low = min(low, 0.9 * u01(hash2(h, 2u, 0u)) + 1.6 * (d.x * (u01(hash2(h, 3u, 0u)) - 0.5) + d.y * (u01(hash2(h, 4u, 0u)) - 0.5)) + 0.9 * dot(d, d));
    } }
    return low;
}

// blots with ragged rims, of every size up to big (u), most of them small, share of the cells 0..1: 1 inside, soft at the rim
fn blots(key: u32, k: u32, l: vec2<f32>, big: f32, share: f32, rag: f32, U: f32) -> f32 {
    if (share <= 0.0) { return 0.0; }
    let s = hash_seed(key, k);
    let cell = 2.2 * big;
    let x = l / cell + 9.0 * vec2<f32>(draw(s, 1u), draw(s, 2u));
    let i = vec2<i32>(floor(x)); let f = x - floor(x);
    var out = 0.0;
    for (var gy = -1; gy <= 1; gy++) { for (var gx = -1; gx <= 1; gx++) {
        let h = hash2(s, u32(wrap_coord(i.x + gx, FREE.x)), u32(wrap_coord(i.y + gy, FREE.y)));
        if (u01(hash2(h, 3u, 0u)) >= share) { continue; }
        let c = u01(hash2(h, 2u, 0u));
        let r = big * (0.12 + 0.88 * c * c * c);
        let d = (f - vec2<f32>(f32(gx) + u01(hash2(h, 0u, 0u)), f32(gy) + u01(hash2(h, 1u, 0u)))) * cell;
        let t = r * (1.0 + 0.75 * rag) - length(d * vec2<f32>(0.75 + 0.4 * u01(hash2(h, 5u, 0u)), 1.0));
        let faint = min(1.0, (r * U) * (r * U));
        out = max(out, faint * clamp(t / max(0.12 * r, 0.7 / U) + 0.5, 0.0, 1.0) * (0.8 + 0.2 * u01(hash2(h, 4u, 0u))));
    } }
    return out;
}

// bowls of every size up to big (u), most of them small: x = depth (u), y = 1 inside
fn bowls(key: u32, k: u32, l: vec2<f32>, big: f32, share: f32, U: f32) -> vec2<f32> {
    if (share <= 0.0) { return vec2<f32>(0.0); }
    let s = hash_seed(key, k);
    let cell = 2.2 * big;
    let x = l / cell + 9.0 * vec2<f32>(draw(s, 1u), draw(s, 2u));
    let i = vec2<i32>(floor(x)); let f = x - floor(x);
    var out = vec2<f32>(0.0);
    for (var gy = -1; gy <= 1; gy++) { for (var gx = -1; gx <= 1; gx++) {
        let h = hash2(s, u32(wrap_coord(i.x + gx, FREE.x)), u32(wrap_coord(i.y + gy, FREE.y)));
        if (u01(hash2(h, 3u, 0u)) >= share) { continue; }
        let c = u01(hash2(h, 2u, 0u));
        let r = big * (0.15 + 0.85 * c * c);
        let d = (f - vec2<f32>(f32(gx) + u01(hash2(h, 0u, 0u)), f32(gy) + u01(hash2(h, 1u, 0u)))) * cell;
        let turn = 6.2832 * u01(hash2(h, 5u, 0u));
        let e = vec2<f32>(cos(turn) * d.x + sin(turn) * d.y, (1.0 + 0.6 * u01(hash2(h, 6u, 0u))) * (cos(turn) * d.y - sin(turn) * d.x)) / r;
        let q = max(1.0 - dot(e, e), 0.0);
        let faint = min(1.0, (r * U) * (r * U));
        out = max(out, faint * vec2<f32>(r * (0.10 + 0.32 * u01(hash2(h, 4u, 0u))) * q * (2.0 - q), clamp(1.8 * q, 0.0, 1.0)));
    } }
    return out;
}

struct Lay { id: u32, l: vec2<f32>, hw: vec2<f32>, own: f32 };      // place from its middle and half its size in u, own: distance to its drawn border (u)

fn course_line(s: u32, r: i32, n: i32) -> f32 { return (u01(hash2(s, u32(wrap_coord(r, n)), 5u)) - 0.5) * 0.09 * params.variety; }

// borders of the bricks of a course, in bricks: (left, right, number) of the one at x
fn cut_at(s: u32, row: i32, x0: f32, cx: i32) -> vec3<f32> {
    let b = params.bond;
    let odd = f32(row & 1);
    var x = x0; var n = cx; var lo = 0.0; var hi = 1.0; var no = 0; var shift = 0.0;
    let headers = (b == 3u && (row & 1) == 1) || (b == 5u && row % 6 == 5);
    if (b == 2u || b == 6u) {                                      // flemish, wild: a long and a short one in turn
        shift = 0.5 * odd;
        if (b == 6u) { shift = floor(6.0 * u01(hash2(s, u32(row), 9u))) / 6.0; }
        x = x - shift;
        let i = i32(floor(x)); let f = x - floor(x);
        var mid = 2.0 / 3.0;
        if (b == 6u && u01(hash2(s, u32(wrap_coord(i, cx)), 100u + u32(row))) < 0.5) { mid = 1.0 / 3.0; }
        if (f < mid) { return vec3<f32>(f32(i) + shift, f32(i) + mid + shift, f32(2 * wrap_coord(i, cx))); }
        return vec3<f32>(f32(i) + mid + shift, f32(i) + 1.0 + shift, f32(2 * wrap_coord(i, cx) + 1));
    }
    if (headers) { x = 2.0 * x - 0.5; let i = i32(floor(x)); return vec3<f32>(0.5 * (f32(i) + 0.5), 0.5 * (f32(i) + 1.5), f32(wrap_coord(i, 2 * cx))); }
    if (b == 0u || b == 3u || b == 5u) { shift = 0.5 * select(odd, 0.0, b == 3u); }
    if (b == 1u) { shift = f32(row % 3) / 3.0; }
    let i = i32(floor(x - shift));
    return vec3<f32>(f32(i) + shift, f32(i) + 1.0 + shift, f32(wrap_coord(i, cx)));
}

fn laid(s: u32, uv: vec2<f32>, U: f32) -> Lay {
    let cx = params.count.x; let cy = params.count.y;
    let W = vec2<f32>(ctx.size);
    let y = uv.y * f32(cy) + 0.05 * params.variety * fr_noise2(hash_seed(s, 6u), uv, vec2<i32>(2, 2), 2, 0.5, W.x);
    var r = i32(floor(y));
    if (y < f32(r) + course_line(s, r, cy)) { r = r - 1; } else if (y >= f32(r + 1) + course_line(s, r + 1, cy)) { r = r + 1; }
    let top = f32(r) + course_line(s, r, cy); let end = f32(r + 1) + course_line(s, r + 1, cy);
    let row = wrap_coord(r, cy);
    let x = uv.x * f32(cx) + 0.16 * params.variety * (u01(hash2(s, u32(row), 8u)) - 0.5);      // no course starts quite where it should
    // joints stray sideways, each in its own way
    let brick = W.x / f32(cx) / U;                                // u
    var c = cut_at(s, row, x, cx);
    let amp = 1.5 * params.variety * params.variety / brick;
    let q = vec2<f32>(c.x, c.y);
    let sl = (u01(hash2(hash_seed(s, 7u), u32(row), u32(wrap_coord(i32(round(q.x * 12.0)), 12 * cx)))) - 0.5) * amp;
    let sr = (u01(hash2(hash_seed(s, 7u), u32(row), u32(wrap_coord(i32(round(q.y * 12.0)), 12 * cx)))) - 0.5) * amp;
    var lo = c.x + sl; var hi = c.y + sr;
    if (x < lo) { c = cut_at(s, row, c.x - 0.01, cx); hi = lo; lo = c.x + (u01(hash2(hash_seed(s, 7u), u32(row), u32(wrap_coord(i32(round(c.x * 12.0)), 12 * cx)))) - 0.5) * amp; }
    else if (x >= hi) { c = cut_at(s, row, c.y + 0.01, cx); lo = hi; hi = c.y + (u01(hash2(hash_seed(s, 7u), u32(row), u32(wrap_coord(i32(round(c.y * 12.0)), 12 * cx)))) - 0.5) * amp; }
    let ku = vec2<f32>(brick, W.y / f32(cy) / U);
    let hw = 0.5 * vec2<f32>(hi - lo, end - top) * ku;
    let l = vec2<f32>(x - 0.5 * (lo + hi), y - 0.5 * (top + end)) * ku;
    return Lay(1u + u32(row) * u32(2 * cx) + u32(c.z), l, hw, 99.0);
}

// bricks that another node laid out: the nearest one, from its box
fn given(p: vec2<i32>, U: f32) -> Lay {
    let n = vec2<i32>(ctx.size);
    var own = textureLoad(pieces, p, 0).r;
    var o = p;
    let q = vec2<i32>(textureLoad(near, p, 0).rg);
    var side = 99.0;
    if (q.x >= 0) { side = sqrt(f32(seed_d2(p, q, n))) / U; }
    if (own == 0u) {
        if (q.x < 0) { return Lay(0u, vec2<f32>(0.0), vec2<f32>(1.0), 0.0); }
        o = p - vec2<i32>(wrap_delta(p.x - q.x, n.x), wrap_delta_y(p.y - q.y, n.y));
        own = textureLoad(pieces, q, 0).r;
        side = -side;
    }
    let box = load_wrapped(reach, o, n);
    let hw = 0.5 * (box.xy + box.zw + 1.0) / U;
    return Lay(own, (0.5 * (box.xy - box.zw) + vec2<f32>(p - o)) / U, hw, side);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let U = params.size / 7.0;                                     // texels per u
    let s = hash_seed(ctx.seed, params.seed);
    var b: Lay;
    if (params.given == 1u) { b = given(p, U); } else { b = laid(s, texel_uv(gid.xy, ctx.size), U); }
    if (b.id == 0u) {
        textureStore(out_dst, p, vec4<f32>(-3.0, -9.0, 1.0, 0.0)); textureStore(out_more, p, vec4<f32>(0.0)); textureStore(out_grain, p, vec4<f32>(0.5, 0.5, 0.0, 0.0)); textureStore(out_number, p, vec4<u32>(0u)); return;
    }
    let me = hash_seed(hash_seed(s, 9u), b.id);
    let v = params.variety;

    // what kind of brick is it? Most are ordinary, a few are not: long tails, not a little of everything everywhere
    let wild = pow(draw(me, 1u), 3.0);                             // how rough for its kind
    let hurt = pow(draw(me, 2u), 3.0);                             // how much was knocked off
    let odd = 1.0 - fr_smooth(0.0, 0.004, draw(me, 3u) - 0.09 * v);         // overburnt: shrunk, bent, dark
    let own_rough = mix(1.0, 0.35 + 2.2 * wild, v) + 0.6 * odd;

    // 1. its place: a little short on some sides, askew
    let half = 0.5 * params.joint / U;
    let a = vec2<f32>(draw(me, 4u) * draw(me, 5u), draw(me, 6u) * draw(me, 7u)) * vec2<f32>(1.1, 0.75) * v + 0.22 * odd;
    let c = vec2<f32>(draw(me, 8u) * draw(me, 9u), draw(me, 10u) * draw(me, 11u)) * vec2<f32>(1.1, 0.75) * v + 0.22 * odd;
    let gone = vec2<f32>(half);
    let shrink = select(0.7, 0.0, params.given == 1u);
    let hw = max(b.hw - gone - 0.5 * shrink * (a + c), vec2<f32>(0.4));
    let at = b.l - 0.5 * shrink * (a - c);
    let lean = 0.030 * v * (draw(me, 12u) - 0.5) * min(1.0, 9.0 / max(hw.x, hw.y));
    let l = vec2<f32>(at.x + lean * at.y, at.y - lean * at.x);
    let turned = hw.y > 1.3 * hw.x;
    let x = select(l, vec2<f32>(l.y, -l.x), turned);               // lengthwise
    let hl = select(hw, hw.yx, turned);

    // 2. the outline: straight, with corners that are a little round; the long edges bow by a millimetre
    let corner = 20u + select(0u, 1u, l.x > 0.0) + select(0u, 2u, l.y > 0.0);
    let round_c = min(0.18 + (0.25 + 1.1 * v * v) * draw(me, corner) * draw(me, corner) + 2.2 * params.worn * (0.4 + draw(me, corner)), 0.45 * min(hw.x, hw.y));
    let e = abs(l) - (hw - round_c);
    var side = round_c - length(max(e, vec2<f32>(0.0))) - min(max(e.x, e.y), 0.0);
    if (params.given == 1u) { side = min(side, b.own - half) + 0.22 * (1.0 - clamp(2.2 * params.recess, 0.0, 1.0)); }              // what is given is what shows: the mortar covers the rim
    let crumb = bn(me, 21u, x, vec2<f32>(0.45), 4, 0.6, U);
    side += (0.04 + 0.34 * v * v + 0.10 * odd + 0.5 * params.worn) * bn(me, 20u, x, vec2<f32>(3.2, 2.2), 5, 0.55, U) + (0.025 + 0.06 * params.torn + 0.12 * params.worn) * crumb * min(own_rough, 1.6);

    // 3. the face
    let fine = bn(me, 27u, x, vec2<f32>(0.5, 0.4), 6, 0.78, U);
    let bow = bn(me, 25u, x, vec2<f32>(9.0, 5.0), 2, 0.5, U);
    let cloud = bn(me, 50u, x, vec2<f32>(6.0, 3.2), 5, 0.55, U);
    let back = max(v * v * (0.22 * (draw(me, 30u) - 0.5) - 0.3 * pow(draw(me, 31u), 9.0)), 0.06 - max(params.recess, 0.0));      // never behind its joints
    var face = back + v * v * (0.12 * (draw(me, 32u) - 0.5) * x.x / hl.x + 0.10 * (draw(me, 33u) - 0.5) * x.y / hl.y)
               + (0.05 + 0.14 * v * draw(me, 34u) * draw(me, 34u) + 0.3 * odd) * bow + 0.05 * v * cloud + 0.045 * (0.45 + 0.55 * own_rough) * fine;
    // drag marks: fine lines lengthwise, where the clay came out of the press
    let drag = bn(me, 26u, x + vec2<f32>(0.0, 0.03 * (draw(me, 35u) - 0.5) * x.x), vec2<f32>(5.0, 0.42), 4, 0.6, U);
    face += 0.022 * own_rough * drag * fr_smooth(-0.3, 0.6, bow + cloud);
    // torn skin: the wire lifted it in flat scabs with a steep rim. Whole stretches of a brick stay plain
    let where_t = fr_smooth(-0.55, 0.25, bn(me, 36u, x, vec2<f32>(6.0, 3.0), 3, 0.5, U) + 1.6 * (draw(me, 37u) - 0.35) * v);
    let tear = params.torn * where_t * mix(1.0, own_rough, 0.6);
    var scab = 0.0;
    if (tear > 0.0) {
        let warp = vec2<f32>(0.40, 0.30) * vec2<f32>(bn(me, 38u, x, vec2<f32>(0.9), 5, 0.65, U), bn(me, 39u, x, vec2<f32>(0.9), 5, 0.65, U));
        let along = vec2<f32>(3.6, 1.5) * (0.7 + 0.6 * draw(me, 49u));
        let t1 = 2.0 * bn(me, 40u, x + warp, along, 5, 0.55, U);
        let t2 = 1.8 * bn(me, 41u, x + warp, 0.38 * along, 4, 0.6, U);
        let s1 = floor(t1) + fr_smooth(0.0, 0.22, t1 - floor(t1)) - 0.35 * (t1 - floor(t1));
        let s2 = floor(t2) + fr_smooth(0.0, 0.3, t2 - floor(t2)) - 0.35 * (t2 - floor(t2));
        scab = 0.17 * s1 + 0.06 * s2;
        face += tear * scab;
    }
    // folds of hand-moulded clay: a lip that is sharp on one side and runs out on the other
    var fold = 0.0;
    if (params.creased > 0.0) {
        let f = bn(me, 42u, vec2<f32>(x.x, 1.5 * x.y + 0.5 * x.x * (draw(me, 43u) - 0.5)), vec2<f32>(4.5, 1.8), 4, 0.5, U);
        for (var k = 0; k < 3; k++) {
            let lap = f - 0.42 + 0.36 * f32(k) + 0.03 * fine;
            let open = fr_smooth(0.05, 0.4, bn(me, 44u + u32(k), x, vec2<f32>(3.2, 2.0), 3, 0.5, U) + 0.9 * (params.creased - 0.55) + 0.5 * v * (draw(me, 47u + u32(k)) - 0.5));
            let lip = open * fr_smooth(-0.03, 0.0, lap);
            face -= lip * exp(-max(lap, 0.0) / 0.14) * (0.12 + 0.22 * draw(me, 51u + u32(k))) * min(own_rough, 1.8);
            fold = max(fold, lip * (1.0 - fr_smooth(0.01, 0.07, lap)));
        }
    }
    // pits: where a pebble or a bit of coal was. Many on a few bricks, hardly any on most
    let pitted = params.pits * mix(0.35, 2.4 * pow(draw(me, 54u), 2.5) + 0.1, v);
    let rag = bn(me, 55u, x, vec2<f32>(0.35), 5, 0.65, U);
    let grit = bn(me, 59u, x, vec2<f32>(0.4), 5, 0.75, U);
    let ragged = bn(me, 22u, x, vec2<f32>(1.2), 5, 0.6, U);
    let herd = clamp(0.55 + 1.5 * bn(me, 24u, x, vec2<f32>(5.0, 3.5), 2, 0.5, U), 0.05, 1.6);          // more of them on one part of the brick
    let wob = x + vec2<f32>(0.09, 0.07) * (vec2<f32>(rag, grit) + 1.4 * ragged);
    let bowl = max(bowls(me, 56u, wob, 0.55, 0.8 * pitted * herd, U), bowls(me, 48u, wob, 0.20, 1.1 * pitted * herd, U));
    let pit = bowl.y;
    face -= bowl.x;

    // 4. what broke off. Each brick has a few places where that may have happened, and on most of them it did not
    let rock = scoop(me, 58u, x, vec2<f32>(1.5, 1.0));
    var cut = 9.0;
    let damage = params.chips * mix(0.45, 0.12 + 2.3 * hurt, v);
    for (var k = 0u; k < 7u; k++) {
        let key = hash_seed(me, 100u + k);
        if (draw(key, 0u) >= 0.85 * damage) { continue; }
        let big = draw(key, 1u);
        let r = min((0.18 + 0.5 * big + 2.2 * pow(big, 9.0)) * (0.35 + 0.9 * min(damage, 1.6)), 0.65 * min(hw.x, hw.y));
        // somewhere on the rim; two of the seven are corners
        var m = vec2<f32>(sign(draw(key, 2u) - 0.5), sign(draw(key, 3u) - 0.5));
        if (k >= 2u) { if (draw(key, 4u) * (hw.x + hw.y) < hw.x) { m.x = 2.0 * draw(key, 5u) - 1.0; } else { m.y = 2.0 * draw(key, 5u) - 1.0; } }
        let d = l - m * hw;
        let stretch = select(vec2<f32>(0.62, 1.0), vec2<f32>(1.0, 0.62), abs(m.x) == 1.0 && abs(m.y) < 1.0);
        let ray = d * stretch;
        // half a hollow, half a flat break across the corner or the edge
        let flat = dot(ray, -normalize(m * select(vec2<f32>(1.0), vec2<f32>(step(0.999, abs(m.x)), step(0.999, abs(m.y))), k >= 2u) + vec2<f32>(0.5 * (draw(key, 7u) - 0.5), 0.5 * (draw(key, 8u) - 0.5))));
        let far = max(length(ray) - 1.35 * r, mix(length(ray), flat * 1.25, 0.35 + 0.6 * draw(key, 9u)) - r) + 0.28 * min(r, 1.0) * ragged;
        cut = min(cut, max(0.08 + (0.35 + 0.45 * draw(key, 6u)) * far, -0.30 - 0.6 * draw(key, 10u)));
    }
    // frost: the fired skin is off, over a part of the face or all of it
    var blown = 0.0;
    if (draw(me, 60u) < params.spalled) {
        blown = fr_smooth(0.0, 0.06, bn(me, 61u, x, vec2<f32>(8.0, 4.5), 6, 0.58, U) + 1.2 * draw(me, 62u) - 0.62);
        face -= blown * (0.25 + 0.5 * draw(me, 63u) * fr_smooth(0.0, 1.2, side) + 0.28 * rock + 0.07 * grit);
    }
    var broken = 0.8 * blown; var lost = 0.0;
    if (cut < 3.0) {
        let floor_ = back + cut + 0.36 * (rock - 0.45) + 0.05 * grit;
        lost = fr_smooth(0.0, 0.12, face - floor_);
        broken = max(broken, fr_smooth(0.0, 0.05, face - floor_));
        face = min(face, floor_);
    }
    // the arris: a quarter round, sharper here and softer there
    let soft = (0.20 + 0.16 * fr_smooth(-0.3, 0.6, bn(me, 64u, x, vec2<f32>(3.0), 2, 0.5, U)) + 0.9 * params.worn) * mix(1.0, 0.6 + 0.8 * draw(me, 65u), v);
    let z = 1.0 - clamp(side / soft, 0.0, 1.0);
    face -= soft * (1.0 - sqrt(max(1.0 - z * z, 0.0)));
    let height = max(face + 1.6 * min(side, 0.0), -3.0);

    // 5. the kiln: smoky middle, bands where others lay across, iron that melted
    let q = x / hl;
    let far = pow(pow(abs(q.x + 0.35 * (draw(me, 70u) - 0.5)), 3.0) + pow(abs(q.y + 0.5 * (draw(me, 71u) - 0.5)), 3.0), 1.0 / 3.0);
    let edge_c = 0.30 + 0.55 * draw(me, 72u);
    // smoke has ragged borders; patches of another clay are sharp here and run out there
    let mottle = bn(me, 83u, x + 0.5 * vec2<f32>(rag, ragged), vec2<f32>(3.0, 1.7), 6, 0.66, U);
    let core = (1.0 - fr_smooth(edge_c - 0.22, edge_c + 0.16, far + 0.26 * cloud + 0.34 * mottle + 0.10 * grit)) * fr_smooth(0.20, 0.8, draw(me, 73u));
    var band = 0.0;
    let one = 1.7 * (draw(me, 74u) - 0.5); let wide = 0.10 + 0.32 * draw(me, 75u);
    let rim = 0.03 + 0.10 * draw(me, 76u);
    if (draw(me, 77u) < 0.55) { band = (1.0 - fr_smooth(wide - rim, wide + rim, abs(q.x - one + 0.05 * cloud + 0.05 * mottle))) * (0.4 + 0.6 * draw(me, 78u)) * (0.75 + 0.35 * cloud); }
    let iron = pow(draw(me, 79u), 2.0);
    let flock = fr_smooth(-0.5, 0.5, bn(me, 80u, x, vec2<f32>(4.0, 2.5), 3, 0.5, U));
    // iron: molten blots of no shape at all, mostly where the smoke is
    let run = x + 0.55 * vec2<f32>(rag + 0.8 * ragged, 0.8 * rag);
    let spots = max(blots(me, 81u, run, 0.9, params.spots * (0.35 + 0.9 * iron) * (0.4 + core) * (0.3 + flock), 0.9 * grit, U), blots(me, 82u, run, 0.22, params.spots * (0.35 + 0.9 * iron), 0.8 * grit, U));
    // sand and crushed brick in the clay: dark and pale grains
    let speck = 0.5 + 0.5 * (blots(me, 84u, x, 0.13, 0.5, rag, U) - blots(me, 85u, x, 0.16, 0.45, rag, U)) + 0.10 * fine;
    let patch_ = 0.5 + 0.5 * clamp(1.7 * mottle + 0.35 * fine * abs(mottle), -1.0, 1.0);
    let shade = (1.0 + 0.10 * cloud + 0.05 * drag + 0.16 * fine + 0.06 * rag + 0.10 * grit * broken) * (1.0 - 0.35 * pit) * (1.0 - 0.40 * fold) * (1.0 + 0.5 * clamp(tear * scab, -0.25, 0.15));
    textureStore(out_dst, p, vec4<f32>(height, side, shade, broken));
    textureStore(out_more, p, vec4<f32>(core, clamp(band, 0.0, 1.0), spots, max(pit, fold)));
    textureStore(out_grain, p, vec4<f32>(patch_, clamp(speck, 0.0, 1.0), tear * scab, lost));
    textureStore(out_number, p, vec4<u32>(b.id, 0u, 0u, 0u));
}
