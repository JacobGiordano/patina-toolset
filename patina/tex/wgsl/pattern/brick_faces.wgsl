// brick_faces, main pass: the face of every brick. Mirror and full description: patina/tex/reference/brick_faces.py.
// Lengths and heights in u = size / 6 (about 1 cm on a common brick). dst: height, shade, holes, distance to the outline; more: the face without
// its outline, broken places.
// #include "lib/detail.wgsl"

const G: f32 = 2.1;                                    // fr_perlin to about -1..1
const FREE: vec2<i32> = vec2<i32>(16384, 16384);       // noise that belongs to a brick does not repeat with the tile

fn draw(key: u32, k: u32) -> f32 {
    return u01(hash2(key, k, 77u));
}

// Fractal noise on the brick, about -1..1: features about size wide and tall (u); what is finer than a texel (1 / U) fades out.
fn bf_noise(key: u32, k: u32, l: vec2<f32>, size: vec2<f32>, octaves: i32, gain: f32, U: f32) -> f32 {
    let s = hash_seed(key, k);
    let q = l / size;
    var c = vec2<f32>(0.8 * q.x - 0.6 * q.y, 0.6 * q.x + 0.8 * q.y) + 9.0 * vec2<f32>(draw(s, 1u), draw(s, 2u));
    var cell = min(size.x, size.y) * U;
    var amp = 1.0;
    var out = 0.0;
    var total = 0.0;
    for (var o = 0; o < octaves; o++) {
        let w = clamp(2.0 - 2.0 / cell, 0.0, 1.0);
        if (w <= 0.0) { break; }
        out = out + amp * w * fr_perlin(hash_seed(s, u32(o)), c, FREE);
        total = total + amp;
        amp = amp * gain;
        cell = cell * 0.5;
        c = vec2<f32>(1.6 * c.x - 1.2 * c.y, 1.2 * c.x + 1.6 * c.y) + 0.37;
    }
    return G * out / max(total, 1e-6);
}

// Broken clay: the lowest of many tilted hollows about size big, that meet in sharp ridges. About 0..1.
fn bf_scoop(key: u32, k: u32, l: vec2<f32>, size: vec2<f32>, tilt: f32, bowl: f32) -> f32 {
    let s = hash_seed(key, k);
    let x = l / size + 9.0 * vec2<f32>(draw(s, 1u), draw(s, 2u));
    let i = vec2<i32>(floor(x));
    let f = x - floor(x);
    var low = 9.0;
    for (var gy = -2; gy <= 2; gy++) {
        for (var gx = -2; gx <= 2; gx++) {
            let h = hash2(s, u32(wrap_coord(i.x + gx, FREE.x)), u32(wrap_coord(i.y + gy, FREE.y)));
            let d = f - vec2<f32>(f32(gx) + u01(hash2(h, 0u, 0u)), f32(gy) + u01(hash2(h, 1u, 0u)));
            let r = dot(d, d);
            let far = max(0.0, r - 1.1);
            low = min(low, 0.9 * u01(hash2(h, 2u, 0u)) + tilt * (d.x * (u01(hash2(h, 3u, 0u)) - 0.5) + d.y * (u01(hash2(h, 4u, 0u)) - 0.5)) + bowl * r + 1.3 * far * far);
        }
    }
    return low;
}

// Small angular holes: some cells of an irregular net fell out. share 0..1. How far inside of one, u; 0 = outside.
fn bf_pits(key: u32, k: u32, l: vec2<f32>, size: f32, share: f32, ragged: f32) -> f32 {
    if (share <= 0.0) { return 0.0; }
    let s = hash_seed(key, k);
    let x = l / size + 9.0 * vec2<f32>(draw(s, 1u), draw(s, 2u));
    let i = vec2<i32>(floor(x));
    let f = x - floor(x);
    var near = 9.0;
    var b = vec2<f32>(0.0);
    var who = 0u;
    for (var gy = -1; gy <= 1; gy++) {
        for (var gx = -1; gx <= 1; gx++) {
            let h = hash2(s, u32(wrap_coord(i.x + gx, FREE.x)), u32(wrap_coord(i.y + gy, FREE.y)));
            let d = vec2<f32>(f32(gx) + u01(hash2(h, 0u, 0u)), f32(gy) + u01(hash2(h, 1u, 0u))) - f;
            if (dot(d, d) < near) { near = dot(d, d); b = d; who = h; }
        }
    }
    if (u01(hash2(who, 2u, 0u)) >= share) { return 0.0; }
    var rim = 9.0;
    for (var gy = -2; gy <= 2; gy++) {
        for (var gx = -2; gx <= 2; gx++) {
            let h = hash2(s, u32(wrap_coord(i.x + gx, FREE.x)), u32(wrap_coord(i.y + gy, FREE.y)));
            if (h == who) { continue; }
            let d = vec2<f32>(f32(gx) + u01(hash2(h, 0u, 0u)), f32(gy) + u01(hash2(h, 1u, 0u))) - f;
            rim = min(rim, 0.5 * dot(d + b, normalize(d - b)));
        }
    }
    return max(rim * size - 0.12 - ragged, 0.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n = vec2<i32>(ctx.size);
    let U = params.size / 6.0;                         // texels per u
    let s = hash_seed(ctx.seed, params.seed);
    // the brick this point belongs to: its own, or the nearest one in a joint
    var own = textureLoad(pieces, p, 0).r;
    var o = p;
    let q0 = vec2<i32>(textureLoad(near, p, 0).rg);
    if (own == 0u && q0.x >= 0) {
        o = p - vec2<i32>(wrap_delta(p.x - q0.x, n.x), wrap_delta_y(p.y - q0.y, n.y));
        own = textureLoad(pieces, q0, 0).r;
    }
    if (own == 0u) {                                   // no brick at all
        textureStore(out_dst, p, vec4<f32>(-2.0, 1.0, 0.0, -9.0));
        textureStore(out_more, p, vec4<f32>(0.0));
        textureStore(out_number, p, vec4<u32>(0u));
        return;
    }
    let me = hash_seed(hash_seed(s, 9u), own);
    let box = load_wrapped(reach, o, n);
    let hw = 0.5 * (box.xy + box.zw + 1.0) / U;        // half the size of the brick, u
    let l = (0.5 * (box.xy - box.zw) + vec2<f32>(p - o)) / U;       // from its middle, u
    // laid by hand: turned and shifted a little
    let lean = 0.018 * 2.0 * params.uneven * (draw(me, 1u) - 0.5) * min(1.0, 9.0 / max(hw.x, hw.y));
    let shift = 0.16 * params.uneven * (vec2<f32>(draw(me, 2u), draw(me, 3u)) - 0.5);
    let at = vec2<f32>(p) + 0.5 + U * (lean * vec2<f32>(l.y, -l.x) + shift);
    let t = vec2<i32>(floor(at));
    let q = vec2<i32>(load_wrapped(near, t, n).rg);
    var side = 40.0;
    if (q.x >= 0) {
        let tw = wrap_coord2(t, n);
        let away = length(vec2<f32>(f32(wrap_delta(tw.x - q.x, n.x)), f32(wrap_delta_y(tw.y - q.y, n.y))) + at - vec2<f32>(t) - 0.5);
        side = select(0.5 - away, away + 0.5, load_wrapped_u(pieces, t, n).r == own) / U;
    }
    side = side - 0.5 * params.joint / U - 0.16 * draw(me, 4u);
    // lengthwise: a brick set on end turns with it
    let x = select(l, vec2<f32>(l.y, -l.x), hw.y > 1.3 * hw.x);

    // 1. the outline: a sharp arris, crumbled, with nicks and a few corners knocked off
    let crumb = bf_noise(me, 21u, x, vec2<f32>(0.5), 5, 0.65, U);
    let torn = 0.35 + 0.65 * min(1.0, params.chips + params.rough);      // a pressed, new brick has a clean arris
    side = side + torn * (0.10 * bf_noise(me, 20u, x, vec2<f32>(2.6), 3, 0.5, U) + 0.09 * crumb);
    let ragged = bf_noise(me, 22u, x, vec2<f32>(1.3), 5, 0.6, U);
    var cut = 9.0;                                     // height of the break: planes that slope down to the outside
    for (var c = 0u; c < 4u; c++) {
        let big = 2.0 * params.chips * pow(draw(me, 30u + c), 5.0);
        if (big <= 0.12) { continue; }                 // two of three corners are whole
        let slant = 0.45 + 0.7 * draw(me, 34u + c);
        let to = hw - l * vec2<f32>(select(-1.0, 1.0, c >= 2u), select(-1.0, 1.0, c % 2u == 1u));
        cut = min(cut, 0.10 + 0.9 * (to.x * sin(slant) + to.y * cos(slant) - 1.7 * big + 0.3 * ragged));
    }
    if (draw(me, 14u) < 0.7 * params.chips) {          // a piece out of one edge
        let along = 1.7 * (draw(me, 15u) - 0.5);
        let up = draw(me, 16u) < 0.7 * hw.x / (hw.x + hw.y) + 0.15;
        let end = select(-1.0, 1.0, draw(me, 17u) < 0.5);
        let c = select(vec2<f32>(end, along), vec2<f32>(along, end), up) * hw;
        let r = min(0.7 + 2.2 * draw(me, 18u) * draw(me, 18u), 0.8 * min(hw.x, hw.y));
        let d = select(l - c, (l - c).yx, up) / vec2<f32>(0.8, 1.7);
        cut = min(cut, 0.10 + 0.6 * (length(d) - r + 0.45 * ragged));
    }
    if (q0.x >= 0) {                                   // no brick lies over the mortar, however it leans
        let drawn = sqrt(f32(seed_d2(p, q0, n)));
        side = min(side, (select(0.5 - drawn, drawn + 0.5, all(o == p)) - 0.5 * params.joint) / U + 0.08);
    }
    let nick = fr_smooth(0.22, 0.5, bf_noise(me, 23u, x, vec2<f32>(3.2, 2.2), 4, 0.55, U)) * (0.25 + 0.9 * draw(me, 5u)) * 2.0 * params.chips;
    var broken = 1.0 - fr_smooth(-0.04, 0.1, side - 0.95 * nick + 0.2 * torn * bf_noise(me, 24u, x, vec2<f32>(0.7), 4, 0.6, U));

    // 2. the face: tilt, bow, drag marks of the clay, dents, pits, folds
    let bad = draw(me, 6u);
    let rough = (0.3 + 0.9 * pow(bad, 1.6)) * 2.0 * params.rough;
    var face = 0.42 * 2.0 * params.uneven * (draw(me, 7u) - 0.5) + 2.0 * params.uneven * (0.18 * (draw(me, 8u) - 0.5) * l.x / max(hw.x, 1.0) * min(1.0, hw.x / 6.0) + 0.3 * (draw(me, 9u) - 0.5) * l.y / max(hw.y, 1.0));
    let drag = bf_noise(me, 26u, vec2<f32>(x.x + 1.6 * (draw(me, 49u) - 0.5) * x.y, x.y), vec2<f32>(2.4, 0.6), 4, 0.55, U);
    let fine = bf_noise(me, 27u, x, vec2<f32>(0.6, 0.45), 6, 0.75, U);
    let bow = bf_noise(me, 25u, x, vec2<f32>(6.0, 3.0), 3, 0.5, U);
    face += (0.10 + 0.40 * draw(me, 19u) * draw(me, 19u)) * bow + 0.06 * rough * drag + (0.02 + 0.04 * rough) * fine;
    let dent = min(rough, 1.6) * fr_smooth(0.3, 0.7, bf_noise(me, 28u, x, vec2<f32>(1.5, 0.9), 4, 0.5, U));
    face -= 0.16 * dent;
    let gather = fr_smooth(0.05, 0.5, bf_noise(me, 29u, x, vec2<f32>(4.0, 2.5), 4, 0.5, U));
    let hole = bf_pits(me, 40u, x, 0.55, 2.0 * params.rough * (0.02 + 0.35 * gather * draw(me, 10u)), 0.11 * bf_noise(me, 41u, x, vec2<f32>(0.45), 6, 0.62, U));
    let pit = fr_smooth(0.0, 0.10, hole);
    face -= min(1.6 * hole, 0.20) * (0.8 + 0.5 * fine) + 0.03 * pit;
    let f = bf_noise(me, 42u, vec2<f32>(x.x, 1.6 * x.y + 0.25 * x.x * (draw(me, 11u) - 0.5)), vec2<f32>(5.0, 1.6), 4, 0.5, U);
    // a fold is a lip: a sharp step on one side that runs out on the other. Open here, closed there
    let lap = f - 0.08 + 0.04 * fine;
    let open = fr_smooth(-0.35, 0.45, bf_noise(me, 48u, x, vec2<f32>(1.6), 3, 0.5, U));
    let folded = fr_smooth(-0.1, 0.3, bf_noise(me, 43u, x, vec2<f32>(5.0, 3.0), 3, 0.5, U) + 1.2 * (params.cracks - 0.5)) * min(1.0, 4.0 * params.cracks) * open;
    let lip = folded * fr_smooth(-0.02, 0.0, lap) * exp(-max(lap, 0.0) / 0.16);
    let fold = folded * fr_smooth(-0.025, 0.0, lap) * (1.0 - fr_smooth(0.02, 0.03 + 0.05 * open, lap));
    face -= (0.3 + 0.9 * pow(bad, 1.6)) * (0.16 * lip + 0.08 * fold);

    // 3. what broke: the skin blown off, chips with a scooped, rough inside
    let grit = bf_noise(me, 44u, x, vec2<f32>(0.4), 5, 0.75, U);
    var blown = 0.0;
    if (draw(me, 12u) < params.spalled) {
        blown = fr_smooth(0.0, 0.07, bf_noise(me, 45u, x, vec2<f32>(7.0, 4.0), 6, 0.6, U) + 0.55 * draw(me, 13u) - 0.62 + 0.3 * params.spalled);
    }
    if (blown > 0.0) { face -= blown * (0.2 + 0.16 * bf_scoop(me, 46u, x, vec2<f32>(2.2, 1.4), 1.6, 0.6) + 0.06 * grit); }
    if (broken > 0.0 || cut < 3.0) {
        let rock = bf_scoop(me, 47u, x, vec2<f32>(1.4, 1.0), 1.7, 0.7);
        face = face + (min(face, 0.4 * face + 0.3 * rock - 0.47 + 0.1 * grit) - face) * broken;
        let floor = cut + 0.45 * (rock - 0.45) + 0.08 * grit;
        broken = max(broken, fr_smooth(0.0, 0.08, face - floor));
        face = min(face, floor);
    }
    broken = max(broken, 0.8 * blown);
    let round = 0.17 + 1.3 * params.worn;
    let e = 1.0 - clamp(side / round, 0.0, 1.0);
    face -= (0.16 + 0.7 * params.worn) * e * e;
    let high = 1.7 * params.proud;
    let height = max(high + face + 9.0 * min(side, 0.0), -2.0);

    // 4. light and dark of the clay: firing clouds, grains, dirt in what is deep
    let cloud = bf_noise(me, 50u, x, vec2<f32>(5.0, 3.0), 6, 0.62, U);
    let shade = 1.0 + 0.16 * cloud + 0.06 * drag + 0.10 * fine - 0.10 * dent - 0.35 * pit - 0.35 * fold;
    textureStore(out_dst, p, vec4<f32>(height, shade, clamp(max(pit, fold), 0.0, 1.0), side));
    textureStore(out_more, p, vec4<f32>(face, broken, 0.0, 0.0));
    textureStore(out_number, p, vec4<u32>(own, 0u, 0u, 0u));
}
