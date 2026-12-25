// water_stains: how far the water has come. Every column of texels has a reach of its own; falling 1, 2, 4, 8 ... texels at a time every
// texel learns the strongest source above it: dst = strength of the source - way / reach, below 0 = dry. step 0 starts from the source.
// Mirror: patina/tex/reference/water_stains.py.
// #include "lib/water.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n = vec2<i32>(ctx.size);
    let here = textureLoad(src, p, 0).r;
    if (params.step == 0) {                            // less water from a narrow source and from the ends of a ledge: the run tapers
        var full = 0.0;
        for (var i = -4; i <= 4; i++) { full = full + clamp(sample_off(src, p, vec2<f32>(f32(i) * params.width / 24.0, 0.0), n).r, 0.0, 1.0) / 9.0; }
        textureStore(out_dst, p, gray4(select(-8.0, min(here, 1.0) * (0.25 + 0.75 * full), here > 0.02)));
        return;
    }
    let s = hash_seed(ctx.seed, params.seed);
    let reach = params.length * wt_column(s, (f32(p.x) + 0.5) / f32(n.x), params.f, params.uneven, f32(n.x)).x;
    textureStore(out_dst, p, gray4(max(here, load_wrapped(src, p - vec2<i32>(0, params.step), n).r - f32(params.step) / reach)));
}
