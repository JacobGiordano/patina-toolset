// rub_off, pass 3: above 0 = coat. The share that is rubbed off, the ragged border of the painted area, and holes, whichever comes first.
// Mirror: patina/tex/reference/rub_off.py.
// #include "lib/fractal.wgsl"
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let key = hash_seed(ctx.seed, params.seed);
    let f = textureLoad(field, p, 0).r;
    let cut = textureLoad(lv, vec2<i32>(0, 0), 0).x;
    var m = select(1.0, cut - f, params.amount > 0.0);
    if (params.amount >= 1.0) { m = -1.0; }
    if (params.has_area == 1u) {
        let a = textureLoad(area, p, 0).r - 0.5;
        let torn = fr_noise(hash_seed(key, 3u), uv, params.edge_cells, 8, 0.72, W);
        m = min(m, 1.4 * a + clamp(1.7 * torn - 0.30 * (f - cut) * clamp(1.0 - 2.0 * a, 0.0, 1.0), -0.62, 0.62));
    }
    if (params.has_hole == 1u) { m = min(m, 0.35 - textureLoad(hole, p, 0).r); }
    textureStore(out_dst, p, gray4(m));
}
