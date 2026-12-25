// rub_off, last pass: what is left of the coat, with a border one texel wide, how thin it is, and the surface with it.
// Mirror: patina/tex/reference/rub_off.py.
// #include "lib/fractal.wgsl"
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n = vec2<i32>(ctx.size);
    let m = textureLoad(src, p, 0).r;
    let g = 0.5 * vec2<f32>(load_wrapped(src, p + vec2<i32>(1, 0), n).r - load_wrapped(src, p - vec2<i32>(1, 0), n).r,
                            load_wrapped(src, p + vec2<i32>(0, 1), n).r - load_wrapped(src, p - vec2<i32>(0, 1), n).r);
    let coat = clamp(m / clamp(length(g), 1e-4, 0.5) + 0.5, 0.0, 1.0);
    let thin = 1.0 - fr_smooth(0.0, 0.35, m);
    let h = textureLoad(height, p, 0).r;
    let full = h + 0.2 * (textureLoad(around, p, 0).r - h) + params.thick * (1.0 - 0.6 * thin);
    textureStore(out_coat, p, gray4(coat));
    textureStore(out_thin, p, gray4(thin));
    textureStore(out_height, p, gray4(h + (full - h) * coat));
}
