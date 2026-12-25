// split_vec2: a Vec2 field's x and y as two Gray fields.
// Mirror: split_vec2() in patina/tex/reference/vec2.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let c = textureLoad(v, p, 0);
    textureStore(out_x, p, gray4(c.r));
    textureStore(out_y, p, gray4(c.g));
}
