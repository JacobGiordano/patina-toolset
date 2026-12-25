// shrink_normal: the mean direction of factor x factor unit vectors.
// ctx.size is the size of the output. Mirror: node_shrink_normal() in patina/tex/reference/surface.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let k = i32(params.factor);
    let p = vec2<i32>(gid.xy);
    var s = vec3<f32>(0.0);
    for (var j = 0; j < k; j++) {
        for (var i = 0; i < k; i++) {
            s += textureLoad(x, p * k + vec2<i32>(i, j), 0).xyz;
        }
    }
    let l = length(s);
    var n = vec3<f32>(0.0, 0.0, 1.0);
    if (l > 1e-12) { n = s / l; }
    textureStore(out_out, p, vec4<f32>(n, 0.0));
}
