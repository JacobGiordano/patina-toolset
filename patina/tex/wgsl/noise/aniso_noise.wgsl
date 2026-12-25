// aniso_noise: horizontal streak noise. sy rows per tile, each a smooth 1D
// value noise with sx cells across and its own random phase; rows blended
// with the quintic fade; octaves double both counts.
// Mirror and full description: patina/tex/reference/aniso_noise.py.
// #include "lib/noise.wgsl"

// Rows keep the quintic fade on purpose, not value_noise's B-spline.
fn aniso_row(sk: u32, sp: u32, u0: f32, j: u32, fx: u32) -> f32 {
    let u = u0 + u01(hash2(sp, j, 0u));
    let iu = floor(u);
    let t = fade_quintic(u - iu);
    let i0 = u32(iu) % fx;
    let i1 = (i0 + 1u) % fx;
    let v0 = u01(hash2(sk, i0, j));
    let v1 = u01(hash2(sk, i1, j));
    return v0 + (v1 - v0) * t;
}

fn aniso_streaks_at(sk: u32, c: vec2<f32>, fx: u32, fy: u32) -> f32 {
    let sp = hash_seed(sk, 0xa150u);
    let iv = floor(c.y);
    let ty = fade_quintic(c.y - iv);
    let j0 = u32(iv) % fy;
    let j1 = (j0 + 1u) % fy;
    let r0 = aniso_row(sk, sp, c.x, j0, fx);
    let r1 = aniso_row(sk, sp, c.x, j1, fx);
    return r0 + (r1 - r0) * ty;
}

// Not noise_octave_weight (lib/noise.wgsl): the two axes have their own cell counts and the
// denser one sets the band limit.
fn aniso_weight(k: u32, fx: u32, fy: u32, size: vec2<u32>) -> f32 {
    if (k == 0u) {
        return 1.0;
    }
    let c = max(f32(fx) / f32(size.x), f32(fy) / f32(size.y));
    return clamp(1.5 - c, 0.0, 1.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let s = hash_seed(ctx.seed, params.seed);
    let sx = u32(params.scale.x);
    let sy = u32(params.scale.y);
    var acc = 0.0;
    var total = 0.0;
    var a = 1.0;
    for (var k = 0u; k < u32(params.octaves); k++) {
        let fx = sx << k;
        let fy = sy << k;
        let wk = aniso_weight(k, fx, fy, ctx.size);
        if (wk > 0.0) {
            var sk = s;
            if (k > 0u) {
                sk = hash_seed(s, k);
            }
            let o = noise_lattice_offset(sk);
            let c = vec2<f32>(
                (f32(gid.x) + 0.5) * f32(fx) / f32(ctx.size.x) + 0.0,
                (f32(gid.y) + 0.5) * f32(fy) / f32(ctx.size.y) + o.y);
            let v = aniso_streaks_at(sk, c, fx, fy);
            let aw = a * wk;
            acc = acc + aw * (v - 0.5);
        }
        total = total + a;
        a = a * params.gain;
    }
    textureStore(out_out, vec2<i32>(gid.xy), gray4(0.5 + acc / total));
}
