// histogram_scan (last pass): t = the value with `position` of the area above it (from
// hist_level, lv.x); output clamp((x - t) / width + 0.5, 0, 1) with width = (1 - contrast) * (max - min),
// a hard step when width is below 1e-6. Mirror: histogram_scan() in patina/tex/reference/histogram.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let l = textureLoad(lv, vec2<i32>(0, 0), 0);
    let v = textureLoad(src, p, 0).r;
    let width = (1.0 - params.contrast) * (l.w - l.z);
    var o = select(0.0, 1.0, v >= l.x);
    if (width >= 1e-6) {
        o = clamp((v - l.x) / width + 0.5, 0.0, 1.0);
    }
    textureStore(out_dst, p, gray4(o));
}
