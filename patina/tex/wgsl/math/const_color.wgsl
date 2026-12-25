// const_color: a constant linear Color field; A = 1.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    textureStore(out_out, vec2<i32>(gid.xy), vec4<f32>(params.value.xyz, 1.0));
}
