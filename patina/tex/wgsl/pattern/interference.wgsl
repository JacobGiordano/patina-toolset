// interference: sum of N seeded radial or straight waves, 0.5 + 0.5 * mean(cos).
// Mirror: patina/tex/reference/interference.py.
// #include "lib/pattern.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let s = hash_seed(ctx.seed, params.seed);
    let uv = texel_uv(gid.xy, ctx.size);
    let n = vec2<i32>(ctx.size);
    let f = params.freq;
    var acc = 0.0;
    for (var i = 0u; i < u32(params.sources); i = i + 1u) {
        let src = vec2<f32>(u01(hash2(s, i, 0u)), u01(hash2(s, i, 1u)));
        let ph = u01(hash2(s, i, 2u));
        let an = u01(hash2(s, i, 3u)) * 6.2831853;
        var t = 0.0;
        if (params.mode == 0u) {
            t = f * periodic_rho(uv, src) + ph;
        } else {
            var kx = i32(round(f * cos(an)));
            let ky = i32(round(f * sin(an)));
            if (kx == 0 && ky == 0) { kx = 1; }
            t = (exact_phase(kx, i32(gid.x), n.x) + exact_phase(ky, i32(gid.y), n.y)) + ph;
        }
        acc = acc + cos(6.2831853 * frac1(t));
    }
    textureStore(out_out, vec2<i32>(gid.xy), gray4(0.5 + 0.5 * acc / f32(params.sources)));
}
