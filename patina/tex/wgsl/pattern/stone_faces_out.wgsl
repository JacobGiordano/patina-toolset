// stone_faces, last pass: the outputs. Hollows are darker and high spots paler, at two small sizes.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let a = textureLoad(src, p, 0);
    let h = max(a.x, 0.0);
    let e1 = clamp(h - textureLoad(tight, p, 0).r, -5.0, 6.0);
    let e2 = clamp(h - textureLoad(wide, p, 0).r, -14.0, 14.0);
    let q = 1.0 + 0.045 * e1 + 0.011 * e2;
    textureStore(out_height, p, gray4(a.x / 176.0));
    textureStore(out_id, p, vec4<u32>(select(0u, textureLoad(number, p, 0).r, a.w > 0.0), 0u, 0u, 0u));
    textureStore(out_piece, p, textureLoad(number, p, 0));
    textureStore(out_edge, p, gray4(clamp(1.0 - a.w / 2.75, 0.0, 1.0)));
    textureStore(out_tone, p, gray4(clamp(max(a.y, 0.25) * q - 0.5, 0.0, 1.0)));
    textureStore(out_holes, p, gray4(a.z));
}
