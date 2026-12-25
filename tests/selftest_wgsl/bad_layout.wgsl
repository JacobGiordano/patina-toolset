// TEST ONLY: reads params.gain, which the broken parameter type packs as i32.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    textureStore(out_out, vec2<i32>(gid.xy), gray4(f32(params.gain) * params.offset));
}
