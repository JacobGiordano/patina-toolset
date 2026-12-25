// remap: Linear map from [from_lo, from_hi] to [to_lo, to_hi]; optional clamp. Reversed ranges flip.
// Polymorphic (Gray or Color, each channel the same way). Mirror: remap() in patina/tex/reference/tone.py.

fn f1(v: f32) -> f32 {
    var d = params.from_hi - params.from_lo;
    if (abs(d) < 1e-6) {
        d = select(1e-6, -1e-6, d < 0.0);
    }
    var t = (v - params.from_lo) / d;
    if (params.clamp == 1u) {
        t = clamp(t, 0.0, 1.0);
    }
    return params.to_lo + (params.to_hi - params.to_lo) * t;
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
