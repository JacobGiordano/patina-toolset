// warp: domain warp of x by a built-in perlin sum, a Vec2 field `by`, or
// the slope of a Gray field `by_slope`; wrapped manual bilinear sampling.
// Polymorphic: x is Gray or Color; store_out writes the right form.
// Mirror and full description: patina/tex/reference/warp.py.
// noise_perlin_at, noise_octave_weight: lib/noise.wgsl; bilinear_wrap_texel: common.wgsl.
// #include "lib/noise.wgsl"

fn warp_noise(s: u32, gid: vec2<u32>, size: vec2<u32>, freq: u32, octaves: u32, axis: u32) -> f32 {
    let sa = hash_seed(s, 0x5741u + axis);
    let n_tex = min(size.x, size.y);
    var acc = 0.0;
    var total = 0.0;
    var a = 1.0;
    for (var k = 0u; k < octaves; k++) {
        let fk = freq << k;
        let wk = noise_octave_weight(k, fk, n_tex, 1.0);
        if (wk > 0.0) {
            let sk = hash_seed(sa, k);
            let o = noise_lattice_offset(sk);
            let c = vec2<f32>(
                (f32(gid.x) + 0.5) * f32(fk) / f32(size.x) + o.x,
                (f32(gid.y) + 0.5) * f32(fk) / f32(size.y) + o.y);
            let n = noise_perlin_at(sk, c, fk) * 1.41421356;
            acc = acc + (a * wk) * n;
        }
        total = total + a;
        a = a * 0.5;
    }
    return acc / total;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n = vec2<i32>(ctx.size);
    let amount = params.amount;
    var d = vec2<f32>(0.0, 0.0);
    if (params.has_by == 1u) {
        let v = textureLoad(by, p, 0);
        d = d + amount * v.xy;
    }
    if (params.has_by_slope == 1u) {
        let gx = (load_wrapped(by_slope, p + vec2<i32>(1, 0), n).r
                  - load_wrapped(by_slope, p - vec2<i32>(1, 0), n).r) * (f32(ctx.size.x) * 0.5);
        let gy = (load_wrapped(by_slope, p + vec2<i32>(0, 1), n).r
                  - load_wrapped(by_slope, p - vec2<i32>(0, 1), n).r) * (f32(ctx.size.y) * 0.5);
        let m = max(sqrt(gx * gx + gy * gy), 1.0);
        d = d + amount * vec2<f32>(gx / m, gy / m);
    }
    if (params.has_by == 0u && params.has_by_slope == 0u) {
        let s = hash_seed(ctx.seed, params.seed);
        let f = u32(params.freq);
        let o = u32(params.octaves);
        d = amount * vec2<f32>(warp_noise(s, gid.xy, ctx.size, f, o, 0u),
                               warp_noise(s, gid.xy, ctx.size, f, o, 1u));
    }
    let c = vec2<f32>(f32(gid.x), f32(gid.y)) + d;
    store_out(p, bilinear_wrap_texel(x, c));
}
