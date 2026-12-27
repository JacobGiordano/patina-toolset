// bricks, pass 2: r = 1 on a brick, 0 in the joint; g = its face, for the light and dark of hollows (no cliff at the outline).
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let a = textureLoad(src, p, 0);
    let U = params.size / 7.0;
    textureStore(out_dst, p, vec4<f32>(clamp(a.g * U + 0.5, 0.0, 1.0), max(a.r, -0.6), 0.0, 0.0));
}
