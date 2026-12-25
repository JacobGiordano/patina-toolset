// fract: the part after the decimal point, x - floor(x), per channel (0 <= out < 1).
// Polymorphic (Numeric -> Like(x)). Mirror: fract() in patina/tex/reference/arith.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let v = fetch_x(p);
    store_out(p, v - floor(v));
}
