// vec2: two Gray fields as the x and y of a Vec2 field.
// Mirror: vec2() in patina/tex/reference/vec2.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    textureStore(out_out, p, vec4<f32>(textureLoad(x, p, 0).r, textureLoad(y, p, 0).r, 0.0, 0.0));
}
