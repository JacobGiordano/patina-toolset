// hist_minmax_reduce: 2 x 2 reduction of (min, max) pairs; ctx.size = output size (ceil(n / 2)).
// Mirror: minmax() in patina/tex/reference/histogram.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(textureDimensions(src));
    var lo = 3.4e38;
    var hi = -3.4e38;
    for (var j = 0; j < 2; j++) {
        for (var i = 0; i < 2; i++) {
            let q = vec2<i32>(gid.xy) * 2 + vec2<i32>(i, j);
            if (q.x < n.x && q.y < n.y) {
                let v = textureLoad(src, q, 0);
                lo = min(lo, v.x);
                hi = max(hi, v.y);
            }
        }
    }
    textureStore(out_dst, vec2<i32>(gid.xy), vec4<f32>(lo, hi, 0.0, 0.0));
}
