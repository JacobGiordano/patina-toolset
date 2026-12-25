// levels: remap [in_lo, in_hi] to [out_lo, out_hi] with a gamma curve, per channel.
// t = clamp((x - in_lo) / max(in_hi - in_lo, 1e-6), 0, 1); y = out_lo + (out_hi - out_lo) * t^(1/gamma).
// gamma > 1 brightens the midtones (as in image editors). Mirror: patina/tex/reference/levels.py.
// Polymorphic (Gray or Color): fetch_x/store_out come from the generated prelude.

fn levels1(v: f32) -> f32 {
    let d = max(params.in_hi - params.in_lo, 1e-6);
    let t = clamp((v - params.in_lo) / d, 0.0, 1.0);
    // pow(0, y) is undefined in WGSL; t = 0 maps to 0.
    var c = 0.0;
    if (t > 0.0) {
        c = pow(t, 1.0 / params.gamma);
    }
    return params.out_lo + (params.out_hi - params.out_lo) * c;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let v = fetch_x(p);
    if (x_channels == 1u) {
        store_out(p, vec4<f32>(levels1(v.r)));
    } else {
        store_out(p, vec4<f32>(levels1(v.r), levels1(v.g), levels1(v.b), 1.0));
    }
}
