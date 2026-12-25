// value_noise: periodic value noise, random values on an integer lattice
// (freq cells per tile): smooth = uniform cubic B-spline over the 4 x 4
// nearest lattice values, linear, or quintic (bilinear with the quintic fade).
// Version 2: smooth was quintic, which leaves square plateaus at the lattice
// points (a cubic Hermite fade has them too: its slope is 0 there).
// Mirror: patina/tex/reference/value_noise.py.
// noise_value_at and the B-spline helpers: lib/noise.wgsl.
// #include "lib/noise.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let f = u32(params.freq);
    let s = hash_seed(ctx.seed, params.seed);
    let o = noise_lattice_offset(s);
    let c = vec2<f32>(
        (f32(gid.x) + 0.5) * f32(f) / f32(ctx.size.x) + o.x,
        (f32(gid.y) + 0.5) * f32(f) / f32(ctx.size.y) + o.y);
    let v = noise_value_at(s, c, vec2<u32>(f, f), params.interp);
    textureStore(out_out, vec2<i32>(gid.xy), gray4(v));
}
