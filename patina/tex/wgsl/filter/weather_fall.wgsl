// weather: one doubling step of the rain runs: whatever sits step texels higher arrives here, weaker by the column's
// own fade. After k steps every texel holds the strongest source within 2^k texels above it.
// Mirror: fall() in patina/tex/reference/weather.py.

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let here = textureLoad(src, p, 0);                          // r, b: strength of streak and stain; g, a: their fade per texel
    let up = textureLoad(src, wrap_coord2_p2(p - vec2<i32>(0, params.step), vec2<i32>(ctx.size)), 0).rb;
    textureStore(out_dst, p, vec4<f32>(max(here.r, up.x * exp(-here.g * f32(params.step))), here.g,
                                       max(here.b, up.y * exp(-here.a * f32(params.step))), here.a));
}
