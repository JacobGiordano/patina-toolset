// aggregate, first pass: no stones yet.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    textureStore(out_next, p, vec4<f32>(1e4, 1e4, 0.0, 0.0));
    textureStore(out_number, p, vec4<u32>(0u));
}
