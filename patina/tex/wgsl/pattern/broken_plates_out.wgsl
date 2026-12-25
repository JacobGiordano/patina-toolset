// broken_plates, last pass: the state of the smallest size as the outputs of the node.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let s = textureLoad(state, p, 0);
    textureStore(out_height, p, gray4(clamp((s.x + 0.6) / 2.2, 0.0, 1.0)));
    textureStore(out_id, p, textureLoad(ident, p, 0));
    let hollow = select(0.0, 1.0, s.y >= 1.5);
    textureStore(out_lip, p, gray4(clamp(s.y - 2.0 * hollow, 0.0, 1.0)));
    textureStore(out_scar, p, gray4(hollow));
    textureStore(out_gap, p, gray4(clamp(s.w, 0.0, 1.0)));
}
