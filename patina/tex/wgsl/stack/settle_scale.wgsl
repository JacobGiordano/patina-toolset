// stack_settle: the layer's own height, scale * profile.
// Products and sums are in passes of their own, so that no driver can fuse them (two runs would then differ in the last bit).
// Mirror: stack_settle() in patina/tex/reference/stack.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    textureStore(out_dst, p, gray4(textureLoad(src, p, 0).r * params.k));
}
