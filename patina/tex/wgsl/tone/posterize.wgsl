// posterize: Quantises each channel to `steps` evenly spaced levels from 0 to 1.
// Polymorphic (Gray or Color, each channel the same way). Mirror: posterize() in patina/tex/reference/tone.py.

fn f1(v: f32) -> f32 {
    let n = f32(params.steps);
    return clamp(floor(v * n), 0.0, n - 1.0) / (n - 1.0);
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
