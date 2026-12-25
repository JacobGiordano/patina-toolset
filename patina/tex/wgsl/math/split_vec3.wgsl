// split_vec3: a Vec3 field's x, y and z as three Gray fields.
// Mirror: split_vec3() in patina/tex/reference/vec3.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let c = textureLoad(v, p, 0);
    textureStore(out_x, p, gray4(c.x));
    textureStore(out_y, p, gray4(c.y));
    textureStore(out_z, p, gray4(c.z));
}
