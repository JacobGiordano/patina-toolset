// repeat: the input tiled count x count times. Output texel p covers input
// texels p * count .. p * count + count - 1 on each axis; they are averaged
// (box filter), so the shrunken copies do not alias.
// Mirror: patina/tex/reference/repeat.py (rows outer, columns inner).

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let c = params.count;
    let base = p * c;
    var acc = vec4<f32>(0.0);
    for (var j = 0; j < c; j++) {
        for (var i = 0; i < c; i++) {
            acc += load_periodic(x, base + vec2<i32>(i, j), n);
        }
    }
    store_out(p, acc * (1.0 / f32(c * c)));
}
