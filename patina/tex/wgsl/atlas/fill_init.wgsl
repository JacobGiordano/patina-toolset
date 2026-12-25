// atlas_fill_init: seeds for the gutter fill: every covered texel (island_id != 0) is a seed.
// Mirror: atlas_fill in patina/tex/reference/atlas.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    var s = vec2<f32>(-1.0, -1.0);
    if (textureLoad(island_id, p, 0).r != 0u) {
        s = vec2<f32>(p);
    }
    textureStore(out_dst, p, vec4<f32>(s, 0.0, 0.0));
}
