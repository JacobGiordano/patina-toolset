// blur_down: box average of params.factor x params.factor texels (decimation).
// ctx.size is the low (output) size. Polymorphic (Gray or Color).
// Mirror: box_down() in patina/tex/reference/blur.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let f = params.factor;
    let base = vec2<i32>(gid.xy) * f;
    var acc = vec4<f32>(0.0);
    for (var j = 0; j < f; j++) {
        for (var i = 0; i < f; i++) {
            acc += textureLoad(src, base + vec2<i32>(i, j), 0);
        }
    }
    store_dst(vec2<i32>(gid.xy), acc * (1.0 / f32(f * f)));
}
