// directional_blur: weighted taps along a line through each texel.
// table rows: (ox, oy, weight, 0) in texels (dblur_table in
// patina/tex/reference/directional_blur.py). params.taps = number of rows.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let count = arrayLength(&table);
    var acc = vec4<f32>(0.0);
    for (var i = 0u; i < count; i++) {
        let e = table[i];
        // n is the render size, a power of two: the mask wrap
        acc = acc + e.z * sample_off_p2(x, p, e.xy, n);
    }
    store_out(p, acc);
}
