// brick_faces, last pass: the outputs. Hollows are darker and high spots paler, at two small sizes.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let a = textureLoad(src, p, 0);
    let b = textureLoad(more, p, 0);
    let e = clamp(1.6 * (b.x - textureLoad(tight, p, 0).r) + 0.5 * (b.x - textureLoad(wide, p, 0).r), -0.30, 0.25);
    textureStore(out_height, p, gray4(a.x / 6.0));
    textureStore(out_id, p, vec4<u32>(select(0u, textureLoad(number, p, 0).r, a.w > 0.0), 0u, 0u, 0u));
    textureStore(out_piece, p, textureLoad(number, p, 0));
    textureStore(out_edge, p, gray4(clamp(1.0 - a.w / 1.5, 0.0, 1.0)));
    textureStore(out_tone, p, gray4(clamp(max(a.y, 0.25) * (1.0 + e) - 0.5, 0.0, 1.0)));
    textureStore(out_holes, p, gray4(a.z));
    textureStore(out_chip, p, gray4(b.y));
}
