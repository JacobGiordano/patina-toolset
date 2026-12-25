// min: Per-channel minimum of a and b (min(a, b) in a recipe).
// Polymorphic (Numeric -> Like(a, b)): fetch_ widens Gray to the other type, store_out writes the
// output type. Mirror: min() in patina/tex/reference/arith.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let a = fetch_a(p);
    let b = fetch_b(p);
    store_out(p, min(a, b));
}
