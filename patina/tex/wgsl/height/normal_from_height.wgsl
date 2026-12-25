// normal_from_height: tangent-space normal from a height field.
// The slope per texel (lib/slope.wgsl), times N for UV units,
// so the strength does not depend on the resolution. params.relief = one height
// unit as a fraction of the tile width; aspect = the tile's height / its width. convention 0 = gl (+y up), 1 = dx.
// Mirror: patina/tex/reference/normal_from_height.py (same operation order).
// #include "lib/slope.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let g = height_slope(p, n);
    let size = f32(ctx.size.x);
    let dhdu = g.x * size;
    let dhdv = -g.y * size / params.aspect;
    let r = params.relief;
    var v = vec3<f32>(-r * dhdu, -r * dhdv, 1.0);
    v = v * (1.0 / sqrt(dot(v, v)));
    if (params.convention == 1u) {
        v.y = -v.y;
    }
    textureStore(out_out, p, vec4<f32>(v * 0.5 + 0.5, 1.0));
}
