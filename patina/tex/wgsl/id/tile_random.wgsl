// tile_random: one random value and colour per id. The id is either an Id field
// (r32uint, as written by tiles, masonry, planks, hex and scatter; 0 = "none" is
// hashed like any other id) or a Gray id in [0, 1) as written by worley (u01 of
// a hash: 24-bit steps). The generated key_id(p) turns either into the integer
// key: the Id itself, or u32(id * 2^24) for a Gray id. Read at the texel itself
// only: ids are never interpolated.
// Mirror: patina/tex/reference/tile_random.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let k = key_id(p);
    let s = hash_seed(ctx.seed, params.seed);
    let value = u01(hash3(s, k, 0u, 0u));
    let r = u01(hash3(s, k, 1u, 0u));
    let g = u01(hash3(s, k, 2u, 0u));
    let b = u01(hash3(s, k, 3u, 0u));
    textureStore(out_value, p, gray4(value));
    textureStore(out_color, p, vec4<f32>(r, g, b, 1.0));
}
