// masonry with id: the texels along the borders of the given pieces, and an empty box (see masonry_box.wgsl) to start from.
// Mirror: given() in patina/tex/reference/masonry.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let me = textureLoad(pieces, p, 0).r;
    let edge = load_wrapped_u(pieces, p + vec2<i32>(1, 0), n).r != me || load_wrapped_u(pieces, p - vec2<i32>(1, 0), n).r != me
            || load_wrapped_u(pieces, p + vec2<i32>(0, 1), n).r != me || load_wrapped_u(pieces, p - vec2<i32>(0, 1), n).r != me;
    textureStore(out_mask, p, gray4(select(0.0, 1.0, edge)));
    textureStore(out_box, p, vec4<f32>(0.0));
}
