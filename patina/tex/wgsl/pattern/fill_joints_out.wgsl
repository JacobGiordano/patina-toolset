// fill_joints, last pass: the outputs. Hollows are darker and high spots paler, at two small sizes.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let a = textureLoad(src, p, 0);
    let b = textureLoad(more, p, 0);
    let e1 = clamp(a.x - textureLoad(tight, p, 0).r, -3.0, 5.0);
    let e2 = clamp(a.x - textureLoad(wide, p, 0).r, -12.0, 6.0);
    let q = 1.0 + 0.022 * e1 + 0.005 * e2;
    textureStore(out_height, p, gray4(a.x / 176.0));
    textureStore(out_fill, p, gray4(a.y / 176.0));
    textureStore(out_stone, p, gray4(a.w));
    textureStore(out_tone, p, gray4(clamp(max(a.z, 0.25) * q - 0.5, 0.0, 1.0)));
    textureStore(out_film, p, gray4(clamp(b.x, 0.0, 1.0) * a.w));
    textureStore(out_holes, p, gray4(clamp(b.y, 0.0, 1.0) * (1.0 - a.w)));
}
