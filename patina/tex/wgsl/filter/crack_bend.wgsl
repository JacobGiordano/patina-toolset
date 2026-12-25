// crack_open, pass 2: texels to the nearest line once the lines have been bent crooked at every size, and how wide the crack is to open
// there. seeds: nearest texel of a line, wide: how wide it is there (0..1), far_: the lines blurred.
// Mirror: patina/tex/reference/crack_open.py.
// #include "lib/fractal.wgsl"

// 0 at the free end of a line, 1 along it: near an end all of the line lies to one side, so its blur has a slope there.
fn cb_end(s: vec2<i32>, n: vec2<i32>) -> f32 {
    let g = 0.5 * vec2<f32>(load_wrapped(far_, s + vec2<i32>(1, 0), n).r - load_wrapped(far_, s - vec2<i32>(1, 0), n).r,
                            load_wrapped(far_, s + vec2<i32>(0, 1), n).r - load_wrapped(far_, s - vec2<i32>(0, 1), n).r);
    return clamp(1.25 - 1.6 * length(g) * params.s_far / max(textureLoad(far_, s, 0).r, 1e-6), 0.0, 1.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let key = hash_seed(ctx.seed, params.seed);
    let bend = W * 0.085 * params.crooked * vec2<f32>(fr_noise(hash_seed(key, 1u), uv, 16, 9, 0.54, W), fr_noise(hash_seed(key, 2u), uv, 16, 9, 0.54, W));
    let q = vec2<f32>(gid.xy) + 0.5 + bend;
    let i = vec2<i32>(floor(q));
    let c = load_wrapped(seeds, i, n).xy;
    var o = vec2<f32>(1e4, 0.0);
    if (c.x >= 0.0) {
        let home = wrap_coord2(i, n);
        let s = vec2<i32>(c);
        let v = vec2<f32>(f32(wrap_delta(s.x - home.x, n.x)), f32(wrap_delta_y(s.y - home.y, n.y))) - (q - vec2<f32>(i) - 0.5);
        o = vec2<f32>(length(v), textureLoad(wide, s, 0).r * cb_end(s, n));
    }
    textureStore(out_dst, vec2<i32>(gid.xy), vec4<f32>(o, 0.0, 0.0));
}
