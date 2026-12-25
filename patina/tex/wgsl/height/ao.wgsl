// ao: horizon-search ambient occlusion (8 directions, wrapped).
// table rows: (ox, oy, distance, 0) in texels, direction-major (see ao_table in
// patina/tex/reference/ao.py). Height to texels: h * relief * N.
// A flat field gives exactly 1. Mirror: patina/tex/reference/ao.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let h0 = textureLoad(height, p, 0).r;
    let hs = params.relief * f32(ctx.size.x);
    let steps = arrayLength(&table) / 8u;
    var occ = 0.0;
    for (var d = 0u; d < 8u; d++) {
        var mt = 0.0;
        for (var j = 0u; j < steps; j++) {
            let e = table[d * steps + j];
            let s = sample_off(height, p, e.xy, n).r;
            mt = max(mt, (s - h0) * hs / e.z);
        }
        occ = occ + mt * mt / (1.0 + mt * mt);
    }
    textureStore(out_out, p, gray4(1.0 - occ / 8.0));
}
