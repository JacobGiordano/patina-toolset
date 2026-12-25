// peel_off, last pass: the skin's edge and the profile. soft = gone, blurred. Mirror: patina/tex/reference/peel_off.py.
// #include "lib/fractal.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let n = vec2<i32>(params.nx, params.ny);
    var key = hash_seed(ctx.seed, params.seed);
    if (params.has_id == 1u) { key = hash_seed(hash_seed(key, 9u), textureLoad(id, p, 0).r); }
    let g = textureLoad(cut, p, 0).r;
    let b = textureLoad(soft, p, 0).r;
    let edge = clamp(4.0 * b * (1.0 - b), 0.0, 1.0);
    let some = fr_smooth(-0.05, 0.25, fr_noise2(hash_seed(key, 16u), uv, n, 3, 0.5, W));      // it curls in stretches
    let floor_ = clamp(0.16 + 0.10 * (u01(hash2(textureLoad(own, p, 0).r, 5u, 0u)) - 0.5) + 0.35 * fr_noise2(hash_seed(key, 17u), uv, n * 2, 9, 0.6, W), 0.0, 0.3);
    textureStore(out_gone, p, gray4(g));
    textureStore(out_edge, p, gray4(edge));
    textureStore(out_height, p, gray4(mix(0.75 + 0.25 * params.curl * edge * some, floor_, g)));
    textureStore(out_piece, p, vec4<u32>(textureLoad(own, p, 0).r, 0u, 0u, 0u));
}
