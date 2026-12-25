// morph_ring: dst = op(prev, op over bilinear samples of src at the offsets in table).
// table rows: (ox, oy, 0, 0), points on the circle of radius r (ring_table in
// patina/tex/reference/morph.py). prev holds the min/max over the disc texels.
// #include "lib/morph.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    var acc = textureLoad(prev, p, 0);
    let count = arrayLength(&table);
    for (var i = 0u; i < count; i++) {
        acc = morph_op(acc, sample_off(src, p, table[i].xy, n), params.op);
    }
    store_dst(p, acc);
}
