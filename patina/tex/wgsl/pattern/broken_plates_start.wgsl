// broken_plates, first pass: a plain surface.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    textureStore(out_next, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 1.0, 0.0));
    textureStore(out_rest, vec2<i32>(gid.xy), vec4<f32>(1.0, 1.0, 0.0, 0.0));
    textureStore(out_number, vec2<i32>(gid.xy), vec4<u32>(0u));
}
