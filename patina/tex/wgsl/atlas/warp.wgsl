// atlas_warp: warp (filter/warp.wgsl) on the atlas. The displacement is the same (by, the slope
// of by_slope from same-island differences per metre, or the built-in noise over the atlas square,
// which follows the UV layout: prefer by=... from 3D noise on atlases); the read is a bilinear
// sample restricted to the centre's island, and a sample that leaves the island keeps the
// texel's own value. Gutter passes through. Mirror: atlas_warp in patina/tex/reference/atlas.py.
// #include "lib/noise.wgsl"
// #include "lib/atlas.wgsl"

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

fn sgrad(p: vec2<i32>, e: vec2<i32>, n: vec2<i32>, own: u32, h0: f32) -> f32 {
    let a = atlas_isl(island_id, p + e, n) == own;
    let b = atlas_isl(island_id, p - e, n) == own;
    if (a && b) {
        return (textureLoad(by_slope, p + e, 0).r - textureLoad(by_slope, p - e, 0).r) * 0.5;
    }
    if (a) {
        return textureLoad(by_slope, p + e, 0).r - h0;
    }
    if (b) {
        return h0 - textureLoad(by_slope, p - e, 0).r;
    }
    return 0.0;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n = vec2<i32>(ctx.size);
    let own = textureLoad(island_id, p, 0).r;
    let v0 = textureLoad(x, p, 0);
    if (own == 0u) {
        store_out(p, v0);
        return;
    }
    let amount = params.amount;
    var d = vec2<f32>(0.0, 0.0);
    if (params.has_by == 1u) {
        let v = textureLoad(by, p, 0);
        d = d + amount * v.xy;
    }
    if (params.has_by_slope == 1u) {
        let h0 = textureLoad(by_slope, p, 0).r;
        let gx = sgrad(p, vec2<i32>(1, 0), n, own, h0) * ctx.texel_density;
        let gy = sgrad(p, vec2<i32>(0, 1), n, own, h0) * ctx.texel_density;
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
    store_out(p, atlas_sample(x, island_id, p, d, n, own, v0));
}
