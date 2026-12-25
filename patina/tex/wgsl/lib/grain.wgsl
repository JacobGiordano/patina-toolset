// Grains, crusts and plates that fill a patch (colonies): cells with crooked borders. Mirror and
// description: patina/tex/reference/grain.py.
// #include "lib/fractal.wgsl"

// How far (cells) the cell lattice is bent at uv; n cells per tile, k = 2 x rough.
fn gr_bend(key: u32, uv: vec2<f32>, n: i32, k: f32, W: f32) -> vec2<f32> {
    return 0.55 * k * vec2<f32>(fr_noise(hash_seed(key, 61u), uv, n, 8, 0.6, W),
                                fr_noise(hash_seed(key, 62u), uv, n, 8, 0.6, W));
}

fn gr_point(s: u32, ci: vec2<i32>, dx: i32, dy: i32, n: i32) -> vec2<f32> {
    let h = hash2(s, u32(wrap_coord(ci.x + dx, n)), u32(wrap_coord(ci.y + dy, n)));
    return vec2<f32>(f32(dx) + 0.5 + 0.9 * (u01(h) - 0.5), f32(dy) + 0.5 + 0.9 * (u01(lowbias32(h)) - 0.5));
}

// The cell around c (cells): same lattice as noise_worley_at with jitter 0.9, plus the true distance to the border. Returns
// (cells to the grain's centre, the grain's random value, cells to its border).
fn gr_cell(s: u32, c: vec2<f32>, n: i32) -> vec3<f32> {
    let ic = floor(c);
    let fr = c - ic;
    let ci = vec2<i32>(ic);
    var o = vec3<f32>(1e9, 0.0, 1e9);
    var p1 = vec2<f32>(0.0, 0.0);
    var k1 = vec2<i32>(9, 9);
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let p = gr_point(s, ci, dx, dy, n);
            let q = p - fr;
            let d = sqrt(q.x * q.x + q.y * q.y);
            if (d < o.x) {
                o.x = d;
                p1 = p;
                k1 = vec2<i32>(dx, dy);
            }
        }
    }
    o.y = u01(hash3(s, u32(wrap_coord(ci.x + k1.x, n)), u32(wrap_coord(ci.y + k1.y, n)), 0x1Du));
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            if (dx == k1.x && dy == k1.y) { continue; }
            let p = gr_point(s, ci, dx, dy, n);
            let e = p - p1;
            let l = sqrt(e.x * e.x + e.y * e.y);
            if (l < 1e-6) { continue; }
            let m = 0.5 * (p1 + p) - fr;
            o.z = min(o.z, (m.x * e.x + m.y * e.y) / l);
        }
    }
    o.z = clamp(o.z, 0.0, 1.0);
    return o;
}
