// mix_id: the id a where t is below a half, else the id b under new numbers. Mirror: patina/tex/reference/mix_id.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    var out = textureLoad(a, p, 0).r;
    if (textureLoad(t, p, 0).r >= 0.5) {
        let other = textureLoad(b, p, 0).r;
        out = select(hash2(other, 1949u, 7u) | 1u, 0u, other == 0u);
    }
    textureStore(out_id, p, vec4<u32>(out, 0u, 0u, 0u));
}
