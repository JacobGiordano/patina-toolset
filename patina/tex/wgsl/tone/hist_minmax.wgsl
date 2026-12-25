// hist_minmax: min and max of a 16 x 16 block of src (over its data channels) -> (min, max).
// ctx.size = number of blocks. Polymorphic src (Gray or Color). Mirror: minmax() in
// patina/tex/reference/histogram.py. First pass of the auto_levels / histogram_scan histogram.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(textureDimensions(src));
    let base = vec2<i32>(gid.xy) * 16;
    var lo = 3.4e38;
    var hi = -3.4e38;
    for (var j = 0; j < 16; j++) {
        for (var i = 0; i < 16; i++) {
            let q = base + vec2<i32>(i, j);
            if (q.x < n.x && q.y < n.y) {
                let v = textureLoad(src, q, 0);
                for (var c = 0u; c < src_channels; c++) {
                    lo = min(lo, v[c]);
                    hi = max(hi, v[c]);
                }
            }
        }
    }
    store_dst(vec2<i32>(gid.xy), vec4<f32>(lo, hi, 0.0, 0.0));
}
