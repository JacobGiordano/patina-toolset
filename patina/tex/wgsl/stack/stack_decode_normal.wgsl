// stack_decode_normal: an encoded normal map (0.5 + 0.5 n, from normal_from_height) back to the
// unit vector n (Vec3, W = 0). Mirror: stack_decode_normal() in patina/tex/reference/stack.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let v = textureLoad(enc, p, 0).xyz * 2.0 - vec3<f32>(1.0);
    let l2 = dot(v, v);
    var n = vec3<f32>(0.0, 0.0, 1.0);
    if (l2 > 1e-12) { n = v * inverseSqrt(l2); }
    textureStore(out_out, p, vec4<f32>(n, 0.0));
}
