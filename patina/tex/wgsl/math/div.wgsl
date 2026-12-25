// div: Quotient a / b (the recipe's /). Divisors closer to 0 than 1e-6 count as +-1e-6, so the result stays finite.
// Polymorphic (Numeric -> Like(a, b)): fetch_ widens Gray to the other type, store_out writes the
// output type. Mirror: div() in patina/tex/reference/arith.py.

// Divisors with |b| < 1e-6 become +-1e-6 (sign kept; 0 counts as positive).
fn safe_div(b: vec4<f32>) -> vec4<f32> {
    let tiny = select(vec4<f32>(1e-6), vec4<f32>(-1e-6), b < vec4<f32>(0.0));
    return select(b, tiny, abs(b) < vec4<f32>(1e-6));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let a = fetch_a(p);
    let b = fetch_b(p);
    store_out(p, a / safe_div(b));
}
