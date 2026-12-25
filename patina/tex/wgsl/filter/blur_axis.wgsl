// blur_axis: one periodic Gaussian pass along params.axis ((1,0) or (0,1)).
// Taps in `table` (normalised, 2 * radius + 1 of them). Pass size = ctx.size.
// Polymorphic (Gray or Color): the same sum on all four channels; store_dst sets A = 1 for Color.
// Mirror: blur_axis() in patina/tex/reference/blur.py (same tap order).

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    var acc = vec4<f32>(0.0);
    for (var k = -params.radius; k <= params.radius; k++) {
        // pass sizes are the render size halved 0 or more times, powers of two: mask wrap
        acc += table[u32(k + params.radius)] * textureLoad(src, wrap_coord2_p2(p + params.axis * k, n), 0);
    }
    store_dst(p, acc);
}
