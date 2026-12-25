// split: a Color field's r, g and b channels as three Gray fields.
// Mirror: split() in patina/tex/reference/colour.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let c = textureLoad(x, p, 0);
    textureStore(out_r, p, gray4(c.r));
    textureStore(out_g, p, gray4(c.g));
    textureStore(out_b, p, gray4(c.b));
}
