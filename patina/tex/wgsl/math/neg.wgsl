// neg: Negation -v (the recipe's unary minus).
// Polymorphic (Numeric -> Like(a)). Mirror: neg() in patina/tex/reference/arith.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let v = fetch_a(p);
    store_out(p, -v);
}
