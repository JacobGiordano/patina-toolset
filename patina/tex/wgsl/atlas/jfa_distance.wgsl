// atlas_jfa_distance: distance to the nearest seed in metres (texels / ctx.texel_density), not
// wrapped. No seed on the island: params.none (metres). Gutter texels: 0.
// Mirror: atlas_distance in patina/tex/reference/atlas.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let c = textureLoad(seeds, p, 0).xy;
    var d = params.none;
    if (textureLoad(island_id, p, 0).r == 0u) {
        d = 0.0;
    } else if (c.x >= 0.0) {
        let e = p - vec2<i32>(c);
        d = sqrt(f32(e.x * e.x + e.y * e.y)) / ctx.texel_density;
    }
    textureStore(out_out, p, gray4(d));
}
