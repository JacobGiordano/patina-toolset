// fbm3d: fractal 3D gradient noise of a position field (metres). scale = cycles per
// metre of the first octave; each octave doubles it and multiplies the amplitude by gain; octaves
// finer than the texel grid fade out (n3_octave_weight). Not periodic. Mirror:
// patina/tex/reference/noise3d.py (fbm3d).
// #include "lib/noise3d.wgsl"

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let pos = textureLoad(position, p, 0).xyz;
    let s = hash_seed(ctx.seed, params.seed);
    let tpu = n3_texels_per_unit(ctx.wrap, ctx.texel_density, ctx.size.x);
    var acc = 0.0;
    var total = 0.0;
    var a = 1.0;
    var fr = params.scale;
    for (var k = 0u; k < u32(params.octaves); k++) {
        let wk = n3_octave_weight(k, fr / tpu);
        if (wk > 0.0) {
            let sk = hash_seed(s, k);
            let n = noise3_perlin(sk, pos * fr + n3_offset(sk));
            var v = n;
            if (params.mode == 1u) {
                let r = 1.0 - abs(n);
                v = r * r;
            } else if (params.mode >= 2u) {
                v = abs(n);
            }
            acc = acc + (a * wk) * v;
        }
        total = total + a;
        a = a * params.gain;
        fr = fr * 2.0;
    }
    var o = acc / total;
    if (params.mode == 0u) {
        o = 0.5 + 0.5 * o;
    } else if (params.mode == 2u) {
        o = 2.0 * o;
    }
    textureStore(out_out, p, gray4(clamp(o, 0.0, 1.0)));
}
