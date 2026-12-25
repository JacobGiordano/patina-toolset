// rub_off, pass 2: how soon the coat goes at each texel. lv = the typical distance from the surface round it (peel_away, histogram).
// Mirror and full description: patina/tex/reference/rub_off.py.
// #include "lib/fractal.wgsl"
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let key = hash_seed(ctx.seed, params.seed);
    let away = textureLoad(height, p, 0).r - textureLoad(around, p, 0).r;
    let top = away / (abs(away) + max(textureLoad(lv, vec2<i32>(0, 0), 0).x, 1e-6));
    var luck = 0.0;
    if (params.has_id == 1u) {
        let i = textureLoad(id, p, 0).r;
        if (i > 0u) { luck = u01(hash2(key, i, 7u)) - 0.5; }
    }
    let wide = fr_noise(hash_seed(key, 1u), uv, params.patch_cells, 6, 0.62, W);
    let fine = fr_noise(hash_seed(key, 2u), uv, params.grain_cells, 6, 0.75, W);
    var f = params.tops * (0.55 * top + 0.45 * luck) + 2.2 * params.patchy * wide + 0.45 * fine;
    if (params.has_density == 1u) {
        let d = clamp(textureLoad(density, p, 0).r, 0.0, 1.0);
        f += 1.6 * (d - 1.0) - 1.5 * (1.0 - fr_smooth(0.0, 0.12, d));
    }
    textureStore(out_dst, p, gray4(f));
}
