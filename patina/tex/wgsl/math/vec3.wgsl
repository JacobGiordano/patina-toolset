// vec3: three Gray fields as the x, y and z of a Vec3 field.
// Mirror: vec3() in patina/tex/reference/vec3.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    textureStore(out_out, p, vec4<f32>(textureLoad(x, p, 0).r, textureLoad(y, p, 0).r,
                                       textureLoad(z, p, 0).r, 0.0));
}
