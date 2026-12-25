// smoothstep: Smooth 0..1 ramp between lo and hi (Hermite t*t*(3-2t)), per channel; hi below lo: it falls from 1 to 0.
// Polymorphic (Gray or Color, each channel the same way). Mirror: smoothstep() in patina/tex/reference/tone.py.

fn f1(v: f32) -> f32 {
    let d = params.hi - params.lo;
    let t = clamp((v - params.lo) / select(max(d, 1e-6), min(d, -1e-6), d < 0.0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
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
