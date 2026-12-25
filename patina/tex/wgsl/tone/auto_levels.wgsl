// auto_levels (last pass): stretch each channel so the low percentile maps to 0 and the high one
// to 1, clamped. lv (1 x 1) = (low value, high value, min, max) from hist_level.
// Polymorphic (Gray or Color). Mirror: auto_levels() in patina/tex/reference/histogram.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let l = textureLoad(lv, vec2<i32>(0, 0), 0);
    let d = max(l.y - l.x, 1e-6);
    let v = fetch_src(p);
    store_dst(p, clamp((v - vec4<f32>(l.x)) / d, vec4<f32>(0.0), vec4<f32>(1.0)));
}
