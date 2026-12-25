// shrink: the mean of factor x factor texels (a supersampled field at its final size).
// ctx.size is the size of the output. Mirror: node_shrink() in patina/tex/reference/surface.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let k = i32(params.factor);
    let p = vec2<i32>(gid.xy);
    var s = vec4<f32>(0.0);
    for (var j = 0; j < k; j++) {
        for (var i = 0; i < k; i++) {
            s += fetch_x(p * k + vec2<i32>(i, j));
        }
    }
    store_out(p, s / f32(k * k));
}
