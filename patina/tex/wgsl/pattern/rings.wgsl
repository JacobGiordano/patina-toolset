// rings: concentric waves around a centre, on the smooth periodic distance.
// Mirror: patina/tex/reference/rings.py.
// #include "lib/pattern.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let uv = texel_uv(gid.xy, ctx.size);
    let rho = periodic_rho(uv, params.center);
    let t = params.freq * rho - params.phase;
    let ew = min(max(params.softness, params.freq / f32(ctx.size.x)), 0.5);
    textureStore(out_out, vec2<i32>(gid.xy), gray4(wave_shape(t, params.shape, ew)));
}
