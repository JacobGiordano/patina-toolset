// pow: Raises each channel to a fixed exponent; values at or below 0 give 0.
// Polymorphic (GrayOrColor -> Like(x)). Mirror: pow() in patina/tex/reference/arith.py.

// pow is undefined for x < 0 and for x == 0 with exponent <= 0: those give 0.
fn pow1(x: f32) -> f32 {
    if (x > 0.0) { return pow(x, params.exponent); }
    return 0.0;
}

fn pow_safe(v: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(pow1(v.x), pow1(v.y), pow1(v.z), pow1(v.w));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let v = fetch_x(p);
    store_out(p, pow_safe(v));
}
