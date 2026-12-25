// masonry, pass 2 start: the height out of the packed field.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    textureStore(out_dst, p, gray4(textureLoad(geo, p, 0).r));
}
