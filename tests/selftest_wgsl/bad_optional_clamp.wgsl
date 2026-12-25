// TEST ONLY: wraps its required input but clamps its optional input at the border.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    var v = load_wrapped(x, p, n).r;
    if (params.has_mask != 0u) {
        v = 0.5 * (v + load_clamped(mask, p + vec2<i32>(3, 0), n).r);
    }
    textureStore(out_out, p, gray4(v));
}
