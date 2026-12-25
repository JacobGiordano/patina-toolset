// One channel of a Color field as Gray (for the histogram passes).

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let v = textureLoad(src, p, 0);
    textureStore(out_dst, p, gray4(v[params.channel]));
}
