// morph_sub: dst = a - b (edge_detect: dilate - erode). Alpha kept at 1.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let v = textureLoad(a, p, 0) - textureLoad(b, p, 0);
    store_dst(p, v);
}
