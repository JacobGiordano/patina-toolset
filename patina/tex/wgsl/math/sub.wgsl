// sub: Difference a - b (the recipe's -). Gray broadcasts to the other input's type.
// Polymorphic (Numeric -> Like(a, b)): fetch_ widens Gray to the other type, store_out writes the
// output type. Mirror: sub() in patina/tex/reference/arith.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let a = fetch_a(p);
    let b = fetch_b(p);
    store_out(p, a - b);
}
