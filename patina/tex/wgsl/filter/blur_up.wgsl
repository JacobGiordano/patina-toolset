// blur_up: wrapped bilinear upsample of the low-resolution field to ctx.size.
// Polymorphic (Gray or Color). Mirror: bilinear_up() in patina/tex/reference/blur.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let uv = texel_uv(gid.xy, ctx.size);
    store_dst(vec2<i32>(gid.xy), bilinear_wrap(src, uv));
}
