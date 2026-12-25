// atlas_gather: gutter fill. Covered texels keep their value; a gutter texel takes the value of
// the nearest covered texel (seeds from an any-island atlas jump flood). Mirror: atlas_fill in
// patina/tex/reference/atlas.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    var q = p;
    if (textureLoad(island_id, p, 0).r == 0u) {
        let c = textureLoad(seeds, p, 0).xy;
        if (c.x >= 0.0) {
            q = vec2<i32>(c);
        }
    }
    store_dst(p, fetch_x(q));
}
