// debris, last pass: the channels.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let a = textureLoad(state, p, 0);
    let b = textureLoad(more, p, 0);
    let id = textureLoad(ident, p, 0).r;
    textureStore(out_height, p, gray4(max(a.x / params.size, 0.0)));
    textureStore(out_id, p, vec4<u32>(id, 0u, 0u, 0u));
    textureStore(out_uv, p, vec4<f32>(a.yz, 0.0, 0.0));
    textureStore(out_cover, p, gray4(select(0.0, 1.0, id > 0u)));
    textureStore(out_grain, p, gray4(a.w));
    textureStore(out_crack, p, gray4(b.x));
    textureStore(out_end, p, gray4(b.y));
    textureStore(out_large, p, gray4(b.z));
    textureStore(out_tint, p, gray4(b.w));
}
