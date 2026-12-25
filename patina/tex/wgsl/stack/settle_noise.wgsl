// stack_settle: the noise of the border, as strong as the surface below is uneven (lv = its 16 % and 84 % values).
// Products and sums are in passes of their own, so that no driver can fuse them (two runs would then differ in the last bit).
// Mirror: stack_settle() in patina/tex/reference/stack.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let l = textureLoad(lv, vec2<i32>(0, 0), 0);
    textureStore(out_dst, p, gray4((textureLoad(src, p, 0).r - 0.5) * (4.0 * params.ragged) * (l.y - l.x)));
}
