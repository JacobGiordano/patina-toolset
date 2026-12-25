// fbm: fractal sum of octaves of perlin, value or worley noise, lacunarity 2
// (so every octave tiles), modes fbm / ridged / billow / turbulence.
// Mirror and full description: patina/tex/reference/fbm.py.
// Lattice, tilted-lattice, worley and octave-weight helpers: lib/noise.wgsl.
// #include "lib/noise.wgsl"

// Signed basis noise in [-1, 1] for octave k (stream sk, fk cells per tile)
// at texel gid. basis: 0 perlin, 1 value, 2 worley.
fn noise_basis(basis: u32, sk: u32, k: u32, gid: vec2<u32>, size: vec2<u32>, fk: u32) -> f32 {
    let o = noise_lattice_offset(sk);
    if (basis == 0u) {
        let t = noise_tilted(k, gid, size, fk, o);
        let p = 0.5 + noise_perlin_tilted(sk, t, fk, k) * 0.70710678;
        return 2.0 * p - 1.0;
    }
    if (basis == 1u) {
        let t = noise_tilted(k, gid, size, fk, o);
        return 2.0 * noise_value_tilted(sk, t, fk, k) - 1.0;
    }
    let c = vec2<f32>(
        (f32(gid.x) + 0.5) * f32(fk) / f32(size.x) + o.x,
        (f32(gid.y) + 0.5) * f32(fk) / f32(size.y) + o.y);
    let r = noise_worley_at(sk, c, i32(fk), 1.0, 0u);
    return 2.0 * min(r.x, 1.0) - 1.0;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let s = hash_seed(ctx.seed, params.seed);
    let freq = u32(params.freq);
    let octaves = u32(params.octaves);
    let mode = params.mode;  // 0 fbm, 1 ridged, 2 billow, 3 turbulence
    let n_tex = min(ctx.size.x, ctx.size.y);
    var acc = 0.0;
    var rw = 1.0;
    var total = 0.0;
    var full = 0.0;
    var a = 1.0;
    for (var k = 0u; k < octaves; k++) {
        let fk = freq << k;
        var density = 1.0;
        if (params.basis != 2u) {
            density = 2.236068;
        }
        let wk = noise_octave_weight(k, fk, n_tex, density);
        if (wk > 0.0) {
            var sk = s;
            if (k > 0u) {
                sk = hash_seed(s, k);
            }
            let n = noise_basis(params.basis, sk, k, gid.xy, ctx.size, fk);
            let aw = a * wk;
            if (mode == 0u) {
                acc = acc + aw * n;
            } else if (mode == 3u) {
                acc = acc + aw * abs(n);
            } else if (mode == 2u) {
                let t = abs(n);
                acc = acc + aw * (t * (2.0 - t));
            } else {
                var r = 1.0 - abs(n);
                r = r * r * rw;
                acc = acc + aw * r;
                rw = clamp(r * 2.0, 0.0, 1.0);
            }
            total = total + aw;
        }
        full = full + a;
        a = a * params.gain;
    }
    var q = acc / total;
    if (mode == 0u) {
        q = 0.5 + 0.5 * (acc / full);
    }
    textureStore(out_out, vec2<i32>(gid.xy), gray4(q));
}
