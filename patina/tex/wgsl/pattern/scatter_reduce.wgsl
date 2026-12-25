// scatter_reduce: box-reduces scatter's stamp input by an integer factor (the stamp
// prefilter; there are no mip chains). Each output texel is the mean of the f x f source
// texels it covers: each row's f texels are summed and divided by f, then the f row means
// are summed and divided by f (small partial sums, so the f32 error stays near 1e-7).
// Mirror: reduce_stamp in patina/tex/reference/scatter.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let f = params.factor;
    let o = vec2<i32>(gid.xy) * f;
    var s = 0.0;
    for (var j = 0; j < f; j = j + 1) {
        var row = 0.0;
        for (var i = 0; i < f; i = i + 1) {
            row = row + textureLoad(src, o + vec2<i32>(i, j), 0).r;
        }
        s = s + row / f32(f);
    }
    textureStore(out_dst, vec2<i32>(gid.xy), gray4(s / f32(f)));
}
