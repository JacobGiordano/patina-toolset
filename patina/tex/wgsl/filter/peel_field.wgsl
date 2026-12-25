// peel_off, pass 2: how loose the skin sits, and the number of the large piece a texel belongs to. Mirror and full description:
// patina/tex/reference/peel_off.py. lv = the typical distance of pass 1.
// #include "lib/detail.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let n = vec2<i32>(params.nx, params.ny);
    var key = hash_seed(ctx.seed, params.seed);
    var luck = 0.0;
    if (params.has_id == 1u) {
        key = hash_seed(hash_seed(key, 9u), textureLoad(id, p, 0).r);
        luck = u01(hash2(key, 1u, 77u)) - 0.5;
    }
    let a = dt_piece(hash_seed(key, 11u), uv, n, W);
    let b = dt_piece(hash_seed(key, 12u), uv, n * 3, W);
    let c = dt_piece(hash_seed(key, 13u), uv, n * 9, W);
    var f = 1.5 * fr_noise2(hash_seed(key, 14u), uv, max(n / 3, vec2<i32>(1)), 4, 0.5, W) + 0.55 * luck
            + (0.15 + 0.35 * params.rough) * (a.loose - 0.5) + (0.05 + 0.25 * params.rough) * (b.loose - 0.5) + 0.14 * params.rough * (c.loose - 0.5)
            + 0.25 * params.rough * fr_noise2(hash_seed(key, 15u), uv, n * 4, 8, 0.7, W);
    if (params.has_height == 1u) {
        let away = textureLoad(height, p, 0).r - textureLoad(around, p, 0).r;
        f += params.edges * away / (abs(away) + max(textureLoad(lv, vec2<i32>(0, 0), 0).x, 1e-6));
    }
    if (params.has_density == 1u) {
        let d = clamp(textureLoad(density, p, 0).r, 0.0, 1.0);
        f += 1.6 * (d - 1.0) - 1.5 * (1.0 - fr_smooth(0.0, 0.12, d));
    }
    textureStore(out_dst, p, gray4(f));
    textureStore(out_piece, p, vec4<u32>(a.own, 0u, 0u, 0u));
}
