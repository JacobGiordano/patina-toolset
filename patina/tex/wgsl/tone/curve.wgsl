// curve: Monotone cubic (PCHIP) through the control points; flat outside them.
// table: one vec4 (x, y, slope, 0) per point, from curve_table() in patina/tex/reference/tone.py.
// Polymorphic (Gray or Color, each channel the same way). Mirror: curve() in patina/tex/reference/tone.py.

fn f1(v: f32) -> f32 {
    let n = arrayLength(&table);
    let first = table[0u];
    let last = table[n - 1u];
    if (v <= first.x) { return first.y; }
    if (v >= last.x) { return last.y; }
    var i = 0u;
    for (var k = 1u; k < n - 1u; k++) {
        if (v >= table[k].x) { i = k; }
    }
    let a = table[i];
    let b = table[i + 1u];
    let h = b.x - a.x;
    let t = (v - a.x) / h;
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    return h00 * a.y + h10 * h * a.z + h01 * b.y + h11 * h * b.z;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let v = fetch_x(p);
    if (x_channels == 1u) {
        store_out(p, vec4<f32>(f1(v.r)));
    } else {
        store_out(p, vec4<f32>(f1(v.r), f1(v.g), f1(v.b), 1.0));
    }
}
