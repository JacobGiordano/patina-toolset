// atlas_slope_march: slope_march on the atlas. The march stops at the island's edge: a step whose
// bilinear read has no tap on the centre's island ends the path (the samples taken so far count).
// Mirror: atlas_slope_march in patina/tex/reference/atlas.py.
// #include "lib/atlas.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let own = textureLoad(island_id, p, 0).r;
    var acc = textureLoad(x, p, 0);
    if (own == 0u) {
        store_out(p, acc);
        return;
    }
    let g = textureLoad(grad, p, 0).xy;
    let m = sqrt(g.x * g.x + g.y * g.y);
    let inv = 1.0 / max(m, 1.0);
    let d = g * inv * params.step;
    var count = 1.0;
    for (var i = 1; i <= params.samples; i++) {
        let o = d * f32(i);
        let w = atlas_taps(island_id, p, o, n, own);
        let ws = atlas_wsum(w);
        if (ws <= 0.0) { break; }
        let v = atlas_tap_sum(x, p, o, w) * (1.0 / ws);
        if (params.mode == 1u) {
            acc = min(acc, v);
        } else if (params.mode == 2u) {
            acc = max(acc, v);
        } else {
            acc = acc + v;
        }
        count = count + 1.0;
    }
    if (params.mode == 0u) {
        acc = acc * (1.0 / count);
    }
    store_out(p, acc);
}
