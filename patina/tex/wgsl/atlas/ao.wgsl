// atlas_ao: ao (height/ao.wgsl) on the atlas: heights in metres (height to texels:
// h * ctx.texel_density; the relief parameter does not apply), taps on the centre's island only
// (a direction whose sample leaves the island stops there). Gutter: 1.
// Mirror: atlas_ao in patina/tex/reference/atlas.py.
// #include "lib/atlas.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let own = textureLoad(island_id, p, 0).r;
    if (own == 0u) {
        textureStore(out_out, p, gray4(1.0));
        return;
    }
    let h0 = textureLoad(height, p, 0).r;
    let hs = ctx.texel_density;
    let steps = arrayLength(&table) / 8u;
    var occ = 0.0;
    for (var d = 0u; d < 8u; d++) {
        var mt = 0.0;
        for (var j = 0u; j < steps; j++) {
            let e = table[d * steps + j];
            let w = atlas_taps(island_id, p, e.xy, n, own);
            let ws = atlas_wsum(w);
            if (ws <= 0.0) { break; }
            let s = atlas_tap_sum(height, p, e.xy, w).r / ws;
            mt = max(mt, (s - h0) * hs / e.z);
        }
        occ = occ + mt * mt / (1.0 + mt * mt);
    }
    textureStore(out_out, p, gray4(1.0 - occ / 8.0));
}
