// combine: three Gray fields as the r, g and b channels of a Color field (A = 1).
// Mirror: combine() in patina/tex/reference/colour.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    textureStore(out_out, p, vec4<f32>(textureLoad(r, p, 0).r, textureLoad(g, p, 0).r,
                                       textureLoad(b, p, 0).r, 1.0));
}
