// by_place: a coarse table of values or colours spread over the tile, with borders that wander. Mirror and full description:
// patina/tex/reference/by_place.py. table = one row per cell, r g b value, linear.
// #include "lib/fractal.wgsl"

fn bp_index(i: i32, n: i32, around: bool) -> i32 {
    return select(clamp(i, 0, n - 1), wrap_coord(i, n), around);
}

fn bp_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return 0.5 * vec4<f32>(2.0 * t2 - t3 - t, 3.0 * t3 - 5.0 * t2 + 2.0, 4.0 * t2 - 3.0 * t3 + t, t3 - t2);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n = params.cells;
    let uv = texel_uv(gid.xy, ctx.size);
    var c = uv * vec2<f32>(n);
    if (params.ragged > 0.0) {
        let s = hash_seed(ctx.seed, params.seed);
        let f = max(max(n.x, n.y), 3);
        let W = f32(ctx.size.x);
        c += 2.4 * params.ragged * vec2<f32>(fr_noise(hash_seed(s, 1u), uv, f, 6, 0.62, W), fr_noise(hash_seed(s, 2u), uv, f, 6, 0.62, W));
    }
    let q = c - 0.5;
    let i0 = floor(q);
    let soft = max(vec2<f32>(params.soft), vec2<f32>(n) / vec2<f32>(ctx.size));
    let t = clamp((q - i0 - 0.5) / soft + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
    let wx = bp_weights(t.x);
    let wy = bp_weights(t.y);
    let around = vec2<bool>(params.wrap == 1u || params.wrap == 3u, params.wrap == 2u || params.wrap == 3u);
    var sum = vec4<f32>(0.0);
    var lo = vec4<f32>(1e9);
    var hi = vec4<f32>(-1e9);
    for (var j = 0; j < 4; j++) {
        let row = bp_index(i32(i0.y) + j - 1, n.y, around.y);
        for (var i = 0; i < 4; i++) {
            let v = table[row * n.x + bp_index(i32(i0.x) + i - 1, n.x, around.x)];
            sum += wy[j] * wx[i] * v;
            lo = min(lo, v);
            hi = max(hi, v);
        }
    }
    sum = clamp(sum, lo, hi);
    textureStore(out_value, p, gray4(sum.w));
    textureStore(out_color, p, vec4<f32>(sum.xyz, 1.0));
}
