// masonry with id: how far the piece under a texel reaches to the left, up, right and down (texels). One flooding pass: takes the
// reach of the same piece params.step texels away. Mirror: given() in patina/tex/reference/masonry.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let me = textureLoad(pieces, p, 0).r;
    var box = textureLoad(src, p, 0);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let o = vec2<i32>(dx, dy) * params.step;
            if ((dx == 0 && dy == 0) || load_wrapped_u(pieces, p + o, n).r != me) { continue; }
            box = max(box, load_wrapped(src, p + o, n) + vec4<f32>(-vec2<f32>(o), vec2<f32>(o)));
        }
    }
    textureStore(out_dst, p, min(box, vec4<f32>(vec2<f32>(n), vec2<f32>(n))));       // a band without ends would never stop
}
