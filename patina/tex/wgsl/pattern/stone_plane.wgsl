// stone_faces: the height as the blurs see it, not lower than the plane of the joints, or every outline would be drawn dark.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    textureStore(out_dst, p, gray4(max(textureLoad(src, p, 0).r, 0.0)));
}
