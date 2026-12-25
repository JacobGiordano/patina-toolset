// threshold: 1 where x >= level, else 0, per channel.
// Polymorphic (Gray or Color, each channel the same way). Mirror: threshold() in patina/tex/reference/tone.py.

fn f1(v: f32) -> f32 {
    return select(0.0, 1.0, v >= params.level);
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
