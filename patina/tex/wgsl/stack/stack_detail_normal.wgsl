// stack_detail_normal: the material normal of a stack that carries a scan's normal detail.
// The slope of normal_from_height (per texel, times N for tile units) plus the detail (a
// Vec2 in height units per tile width / height; aspect = the tile's height / its width), DirectX convention (+y down), unit vector, W = 0.
// Mirror: patina/tex/reference/stack_detail.py (same operation order).
// #include "lib/slope.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let g = height_slope(p, n);
    let size = f32(ctx.size.x);
    let d = textureLoad(detail, p, 0).xy;
    let r = params.relief;
    var v = vec3<f32>(-r * (g.x * size + d.x), -r * (g.y * size + d.y) / params.aspect, 1.0);
    v = v * (1.0 / sqrt(dot(v, v)));
    textureStore(out_out, p, vec4<f32>(v, 0.0));
}
