// atlas_directional_blur: directional_blur on the atlas. Taps from `table` (ox, oy, weight, 0),
// each a bilinear read restricted to the centre's island; the sum is divided by the weight of the
// kept taps. Gutter passes through. Mirror: atlas_directional_blur in patina/tex/reference/atlas.py.
// #include "lib/atlas.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let own = textureLoad(island_id, p, 0).r;
    let v0 = textureLoad(x, p, 0);
    if (own == 0u) {
        store_out(p, v0);
        return;
    }
    let count = arrayLength(&table);
    var acc = vec4<f32>(0.0);
    var wsum = 0.0;
    for (var i = 0u; i < count; i++) {
        let e = table[i];
        let w = atlas_taps(island_id, p, e.xy, n, own);
        acc = acc + e.z * atlas_tap_sum(x, p, e.xy, w);
        wsum = wsum + e.z * atlas_wsum(w);
    }
    if (wsum > 0.0) {
        store_out(p, acc * (1.0 / wsum));
    } else {
        store_out(p, v0);
    }
}
