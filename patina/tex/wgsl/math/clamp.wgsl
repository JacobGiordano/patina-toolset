// clamp: Clamps each channel to lo..hi (hi wins when lo > hi).
// Polymorphic (Numeric -> Like(x)). Mirror: clamp() in patina/tex/reference/arith.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let v = fetch_x(p);
    store_out(p, min(max(v, vec4<f32>(params.lo)), vec4<f32>(params.hi)));
}
