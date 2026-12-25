// stone_faces, main pass: the broken face of every piece. Mirror and full description: patina/tex/reference/stone_faces.py.
// Lengths in u = size / 11 (about 1 cm on a stone wall), heights in size / 176. dst: height, shade, holes, distance to the outline (u).
// #include "lib/detail.wgsl"

const G: f32 = 2.1;                                    // fr_noise to about -1..1
const FREE: vec2<i32> = vec2<i32>(16384, 16384);       // noise that belongs to a piece does not repeat with the tile

fn draw(key: u32, k: u32) -> f32 {
    return u01(hash2(key, k, 77u));
}

// Fractal noise at a point of the piece (x in cells, cell = texels per cell along its shorter side), about -1..1.
fn sf_noise(key: u32, x: vec2<f32>, octaves: i32, gain: f32, cell: f32) -> f32 {
    var c = x;
    var size = cell;
    var amp = 1.0;
    var out = 0.0;
    var total = 0.0;
    for (var o = 0; o < octaves; o++) {
        let w = clamp(2.0 - 2.0 / size, 0.0, 1.0);
        if (w > 0.0) { out = out + amp * w * fr_perlin(hash_seed(key, u32(o)), c, FREE); }
        total = total + amp;
        amp = amp * gain;
        size = size * 0.5;
        c = vec2<f32>(1.6 * c.x - 1.2 * c.y, 1.2 * c.x + 1.6 * c.y) + 0.37;
    }
    return G * out / total;
}

// Broken planes: the nearest point of a jittered lattice owns a plane at its own height and tilt. Between two planes there is a step, as
// crisp as crisp says (cells). Returns height, shade, both about -0.5..0.5 and without a jump.
fn sf_planes(key: u32, x: vec2<f32>, tilt: f32, crisp: f32) -> vec2<f32> {
    let i = vec2<i32>(floor(x));
    let f = x - floor(x);
    var d1 = 9.0;
    var d2 = 9.0;
    var a = vec2<f32>(0.0);
    var b = vec2<f32>(0.0);
    for (var gy = -1; gy <= 1; gy++) {
        for (var gx = -1; gx <= 1; gx++) {
            let h = hash2(key, u32(wrap_coord(i.x + gx, FREE.x)), u32(wrap_coord(i.y + gy, FREE.y)));
            let d = f - vec2<f32>(f32(gx) + u01(hash2(h, 0u, 0u)), f32(gy) + u01(hash2(h, 1u, 0u)));
            let r = dot(d, d);
            if (r >= d2) { continue; }
            let v = vec2<f32>(u01(hash2(h, 2u, 0u)) - 0.5 + 2.0 * tilt * (d.x * (u01(hash2(h, 3u, 0u)) - 0.5) + d.y * (u01(hash2(h, 4u, 0u)) - 0.5)), u01(hash2(h, 5u, 0u)) - 0.5);
            if (r < d1) { d2 = d1; b = a; d1 = r; a = v; } else { d2 = r; b = v; }
        }
    }
    let t = 0.5 + 0.5 * fr_smooth(0.0, crisp, sqrt(d2) - sqrt(d1));
    return b + (a - b) * t;
}

// The minerals a stone is made of: grains of several sizes, each pale or dark in its own way, about -0.5..0.5.
fn sf_minerals(key: u32, uv: vec2<f32>, n: i32, W: f32) -> f32 {
    var out = 0.0;
    for (var o = 0; o < 3; o++) {
        let m = n >> u32(o);
        let w = clamp(2.0 - 1.3 * f32(m) / W, 0.0, 1.0);
        let k = hash_seed(key, u32(o));
        let x = uv * f32(m) + 0.8 * vec2<f32>(fr_noise(hash_seed(k, 1u), uv, m, 1, 0.5, W), fr_noise(hash_seed(k, 2u), uv, m, 1, 0.5, W));
        let i = vec2<i32>(floor(x));
        let f = x - floor(x);
        var d1 = 9.0;
        var d2 = 9.0;
        var a = 0.5;
        var b = 0.5;
        for (var gy = -1; gy <= 1; gy++) {
            for (var gx = -1; gx <= 1; gx++) {
                let h = hash2(k, u32(wrap_coord(i.x + gx, m)), u32(wrap_coord(i.y + gy, m)));
                let d = f - vec2<f32>(f32(gx) + u01(hash2(h, 0u, 0u)), f32(gy) + u01(hash2(h, 1u, 0u)));
                let r = dot(d, d);
                if (r >= d2) { continue; }
                let v = u01(hash2(h, 5u, 0u));
                if (r < d1) { d2 = d1; b = a; d1 = r; a = v; } else { d2 = r; b = v; }
            }
        }
        let t = 0.5 + 0.5 * fr_smooth(0.0, 0.25, sqrt(d2) - sqrt(d1));
        let v = b + (a - b) * t - 0.5;
        out = out + w * v * (0.5 + 2.0 * v * v) * 1.2;
    }
    return out;
}

fn sf_ridge(key: u32, x: vec2<f32>, octaves: i32, cell: f32) -> f32 {
    var c = x;
    var size = cell;
    var amp = 1.0;
    var out = 0.0;
    var total = 0.0;
    for (var o = 0; o < octaves; o++) {
        let w = clamp(2.0 - 2.0 / size, 0.0, 1.0);
        if (w > 0.0) { out = out + amp * w * (0.6 - 3.0 * abs(fr_perlin(hash_seed(key, u32(o)), c, FREE))); }
        total = total + amp;
        amp = amp * 0.5;
        size = size * 0.5;
        c = vec2<f32>(1.6 * c.x - 1.2 * c.y, 1.2 * c.x + 1.6 * c.y) + 0.37;
    }
    return out / total;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n = vec2<i32>(ctx.size);
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let U = params.size / 11.0;                        // texels per u
    let f8 = params.f;                                 // cells of 8 u per tile
    let s = hash_seed(ctx.seed, params.seed);
    // the outline is broken: look up the piece at a place pushed about
    let w1 = G * fr_noise(hash_seed(s, 1u), uv, f8, 3, 0.5, W);
    let w2 = G * fr_noise(hash_seed(s, 2u), uv, f8, 3, 0.5, W);
    let w3 = G * fr_noise(hash_seed(s, 3u), uv, f8 * 5, 4, 0.6, W);
    let w4 = G * fr_noise(hash_seed(s, 4u), uv, f8 * 5, 4, 0.6, W);
    let push = params.ragged * U * vec2<f32>(0.9 * w1 + 0.45 * w3, 0.9 * w2 + 0.45 * w4);
    let at = vec2<f32>(p) + 0.5 + push;
    let t = vec2<i32>(floor(at));
    let q = vec2<i32>(load_wrapped(near, t, n).rg);
    var own = load_wrapped_u(pieces, t, n).r;
    var o = t;                                         // a texel of the piece this point belongs to
    var bd = 40.0 * U;
    if (q.x >= 0) {
        let tw = wrap_coord2(t, n);
        let dq = vec2<f32>(f32(wrap_delta(tw.x - q.x, n.x)), f32(wrap_delta_y(tw.y - q.y, n.y)));
        let away = length(dq + at - vec2<f32>(t) - 0.5);
        bd = away + 0.5;
        if (own == 0u) { bd = 0.5 - away; o = t - vec2<i32>(dq); own = load_wrapped_u(pieces, q, n).r; }
    }
    bd = (bd - 0.5 * params.joint) / U;
    if (own == 0u) {                                   // no piece at all
        textureStore(out_dst, p, vec4<f32>(-60.0, 1.0, 0.0, -8.0));
        textureStore(out_number, p, vec4<u32>(0u));
        return;
    }
    let box = load_wrapped(reach, o, n);
    let half = 0.5 * (box.xy + box.zw + 1.0) / U;      // half the size of the piece, u
    let l = (0.5 * (box.xy - box.zw) + vec2<f32>(p - o)) / U;       // from its middle, u
    let key = hash_seed(hash_seed(s, 9u), own);

    // what kind of stone
    var lay = fr_smooth(-0.12, 0.12, params.layered * 1.24 - 0.12 - draw(key, 1u)) * (0.65 + 0.35 * draw(key, 2u));
    if (params.has_bedding == 1u) { lay = clamp(textureLoad(bedding, p, 0).r, 0.0, 1.0); }
    let pit = fr_smooth(-0.12, 0.12, params.pitted * 1.24 - 0.12 - draw(key, 3u)) * (0.5 + 0.5 * draw(key, 4u));
    var hi = 48.0 * params.proud * (1.0 + 1.1 * params.uneven * (draw(key, 5u) - 0.5));
    hi = hi * clamp(0.5 + 0.09 * min(half.x, half.y), 0.5, 1.0);   // a small stone does not stand out as far
    if (params.has_out == 1u) { hi = 96.0 * params.proud * textureLoad(stand, p, 0).r; }
    let lean = 14.0 * params.uneven * (l.x / max(half.x, 1.0) * (draw(key, 6u) - 0.5) + l.y / max(half.y, 1.0) * (draw(key, 7u) - 0.5));
    var turn = 0.9 * (draw(key, 8u) - 0.5) * (1.0 - 0.75 * lay);
    if (half.y > 1.7 * half.x) { turn += 1.5707963; }  // set on edge
    let co = cos(turn);
    let si = sin(turn);
    let x = vec2<f32>(co * l.x + si * l.y, co * l.y - si * l.x);

    let q1 = G * fr_noise(hash_seed(key, 11u), uv, params.f7, 4, 0.5, W);
    let q2 = G * fr_noise(hash_seed(key, 12u), uv, params.f7, 4, 0.5, W);
    let q3 = 1.5 * fr_noise(hash_seed(key, 13u), uv, f8 * 10, 1, 0.5, W);
    let q4 = 1.5 * fr_noise(hash_seed(key, 14u), uv, f8 * 10, 1, 0.5, W);
    let q12 = vec2<f32>(q1, q2);
    let q34 = vec2<f32>(q3, q4);
    // broken planes of three sizes; in layered stones they lie flat
    let flat = vec2<f32>(1.0, 1.0 + 1.4 * lay);
    let crisp = 0.04 + 0.22 * fr_smooth(-0.3, 0.6, w2 + 0.5 * w3) + 0.3 * params.worn;
    let fa = sf_planes(hash_seed(key, 21u), (x + 2.2 * q12) / 11.0 * flat, 1.0, crisp);
    let fb = sf_planes(hash_seed(key, 22u), (x + 1.2 * q12 + 0.3 * q34) / 4.0 * flat, 1.2, crisp);
    let fc = sf_planes(hash_seed(key, 23u), (x + 0.35 * q34) / 1.3 * flat, 1.3, 0.10 + crisp);
    // beds: hard and soft layers, split along the bedding
    var beds = 0.0;
    var bed_shade = 0.0;
    var slit = 0.0;
    if (lay > 0.0) {
        let y = x.y * 0.48 + 1.5 * sf_noise(hash_seed(key, 31u), x / vec2<f32>(11.0, 8.0), 4, 0.5, 8.0 * U) + 0.18 * sf_noise(hash_seed(key, 32u), x * vec2<f32>(0.9, 2.0), 1, 0.5, 0.5 * U);
        let j = floor(y);
        let r = y - j;
        let ka = hash_seed(key, 33u);
        let la = u01(hash2(ka, u32(wrap_coord(i32(j), FREE.x)), 0u));
        let lb = u01(hash2(ka, u32(wrap_coord(i32(j) + 1, FREE.x)), 0u));
        let step = la + (lb - la) * fr_smooth(0.80, 1.0, r);
        slit = exp(-abs(r - 0.9) * 18.0) * fr_smooth(-0.2, 0.5, 1.5 * fr_perlin(hash_seed(key, 34u), vec2<f32>(x.x / 5.0, j * 3.7 + 0.5), FREE));
        let fine = sf_noise(hash_seed(key, 35u), x * vec2<f32>(0.476, 1.15) + 0.4 * q34, 5, 0.6, 0.87 * U);
        beds = lay * (19.0 * (step - 0.5 - 0.35 * slit) + 4.0 * fine);
        bed_shade = lay * (0.42 * (step - 0.5) * (1.0 - 0.3 * r) + 0.15 * fine);
    }
    let md = G * fr_noise(hash_seed(key, 41u), uv, i32(f32(f8) * 3.64 + 0.5), 6, 0.6, W);
    let rd = sf_ridge(hash_seed(key, 42u), x / 5.0 * flat, 4, 5.0 * U / flat.y);
    let fi = 0.75 * dt_pink(hash_seed(key, 43u), uv, f8 * 16, W);
    let mineral = sf_minerals(hash_seed(key, 48u), uv, f8 * 40, W);
    let cr = sf_ridge(hash_seed(key, 44u), x * 2.2, 3, U / 2.2);
    var hollow = 0.0;
    if (pit > 0.0) {
        let z = G * fr_noise(hash_seed(key, 45u), uv, i32(f32(f8) * 2.8 + 0.5), 6, 0.62, W) + 0.35 * 1.5 * fr_noise(hash_seed(key, 46u), uv, params.f7, 1, 0.5, W);
        hollow = pit * fr_smooth(0.12, 0.70, z);
    }
    let crack = dt_hairline(hash_seed(key, 47u), uv + 0.35 * U / W * q34, f8, params.cracks * (0.4 + 0.6 * draw(key, 9u)), 0.09 * U, W);
    var grit = fr_smooth(-0.4, 0.4, q2 + 0.8 * fb.y + 0.4 * md);
    grit = params.rough * 2.0 * max(grit, 0.6 * pit);
    let big = params.broken * 1.6667;
    let own_size = clamp(min(half.x, half.y) / 10.0, 0.3, 1.0);    // a small stone has no deep planes, or it would lie half under the mortar
    let fine = (1.0 - 0.6 * params.worn);

    let face = hi + lean + 7.0 * q1 + big * own_size * ((32.0 - 14.0 * lay) * fa.x + (13.0 - 3.0 * lay) * fb.x) + (1.5 + (3.0 + 2.0 * pit) * grit) * fc.x
             + (1.5 + 3.5 * grit) * md + 2.2 * rd + fine * (0.7 + 1.5 * grit) * fi + beds - 11.0 * hollow - 7.0 * crack + fine * (0.5 + 1.2 * grit) * cr;
    // the outline is broken off: steep in some places, sloping in others
    let slope = (12.0 + 44.0 * fr_smooth(-0.45, 0.35, w1 + 0.8 * q2)) * (1.0 - 0.7 * params.worn);
    let rim = 5.0 + slope * (bd + 0.3 + min(big, 1.4) * 0.55 * (fb.x + 0.4 * fc.x)) + 2.0 * md;
    let k = 2.5 + 14.0 * params.worn;
    let e = max(0.0, 1.0 - abs(face - rim) / k);
    let height = max(min(face, rim) - 0.25 * k * e * e, -60.0);
    let shade = 0.94 + 0.20 * q1 + 0.18 * fa.y + 0.27 * fb.y + 0.17 * fc.y + 0.21 * md + 0.25 * fi + (0.08 + 0.26 * draw(key, 10u) * draw(key, 10u)) * mineral + 0.12 * cr - 0.45 * crack + bed_shade - 0.30 * hollow;
    textureStore(out_dst, p, vec4<f32>(height, shade, clamp(max(crack, max(hollow, lay * slit)), 0.0, 1.0), bd));
    textureStore(out_number, p, vec4<u32>(own, 0u, 0u, 0u));
}
