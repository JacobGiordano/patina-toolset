// sharpen_combine: out = x + amount * (x - b), b = blurred x; clamp to [0, 1] if
// params.clamp_out == 1. Alpha kept at 1. See patina/tex/reference/blurred.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let v = textureLoad(x, p, 0);
    var o = v + params.amount * (v - textureLoad(b, p, 0));
    if (params.clamp_out == 1u) {
        o = clamp(o, vec4<f32>(0.0), vec4<f32>(1.0));
    }
    store_dst(p, o);
}
