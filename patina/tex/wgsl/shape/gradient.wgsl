// gradient: tileable linear ramp (triangle: 0.5 at the border, 1 at a quarter, 0 at
// three quarters of each cycle) or radial falloff on the smooth periodic distance.
// Mirror: patina/tex/reference/gradient.py.
// #include "lib/pattern.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    var v = 0.0;
    if (params.mode == 0u) {
        let n = vec2<i32>(ctx.size);
        let t = (exact_phase(params.freq.x, i32(gid.x), n.x)
                 + exact_phase(params.freq.y, i32(gid.y), n.y)) + params.phase;
        v = 1.0 - 2.0 * abs(frac1(t + 0.25) - 0.5);
    } else {
        let rho = periodic_rho(texel_uv(gid.xy, ctx.size), params.center);
        let r = params.radius / f32(ctx.size.x);
        v = 1.0 - clamp(rho / r, 0.0, 1.0);
    }
    textureStore(out_out, vec2<i32>(gid.xy), gray4(v));
}
