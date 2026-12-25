// sin: sine per channel, x in radians (out in -1..1).
// Polymorphic (Numeric -> Like(x)). Mirror: sin() in patina/tex/reference/arith.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    store_out(p, sin(fetch_x(p)));
}
