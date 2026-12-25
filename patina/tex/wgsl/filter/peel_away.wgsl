// peel_off, pass 1: how far each texel stands from the surface round it. Mirror: exposed() in patina/tex/reference/peel_off.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    textureStore(out_dst, p, gray4(abs(textureLoad(height, p, 0).r - textureLoad(around, p, 0).r)));
}
