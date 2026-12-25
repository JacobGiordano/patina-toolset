// debris, first pass: the ground, bare. Heights in tile widths inside the node.
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    var h = 0.0;
    if (params.has_ground == 1u) { h = textureLoad(ground, p, 0).r * params.size; }
    textureStore(out_next, p, vec4<f32>(h, 0.5, 0.5, 0.5));
    textureStore(out_rest, p, vec4<f32>(0.0, 0.0, 0.0, 0.5));
    textureStore(out_number, p, vec4<u32>(0u));
}
