// seep, pass 1 (march): the signed stain field G (0 on the front), its smooth twin Gs and the
// fading tail. Mirror and full description: seep_march() in patina/tex/reference/seep.py.
// The edge-noise helpers are copies of the ones in pattern/colonies_field.wgsl (each kernel
// file is compiled on its own).
// #include "lib/noise.wgsl"

const COL_GAIN: f32 = 0.7;
const COL_SQRT2: f32 = 1.4142135;
// Raw tilted-lattice perlin of octave k at tile coordinates (u, v): fbm's lattice at any point.
fn col_tilted(sk: u32, k: u32, u: f32, v: f32, fk: u32) -> f32 {
    let o = noise_lattice_offset(sk);
    let U = u * f32(fk);
    let V = v * f32(fk);
    let f = f32(fk);
    var c: vec2<f32>;
    if (k % 2u == 0u) {
        c = vec2<f32>((2.0 * U + V) + o.x, ((2.0 * V - U) + f) + o.y);
    } else {
        c = vec2<f32>(((2.0 * U - V) + f) + o.x, (U + 2.0 * V) + o.y);
    }
    return noise_perlin_tilted(sk, c, fk, k);
}

// Fractal noise in about [-1, 1] and its first COL_COARSE octaves over the same divisor
// (edge_noise2 in the reference).
const COL_COARSE: u32 = 3u;

fn col_edge_noise2(s: u32, u: f32, v: f32, nb: u32, n_tex: u32, octaves: u32) -> vec2<f32> {
    var acc = 0.0;
    var coarse = 0.0;
    var full = 0.0;
    var a = 1.0;
    for (var k = 0u; k < octaves; k++) {
        if (k == COL_COARSE) {
            coarse = acc;
        }
        let fk = nb << k;
        let wk = noise_octave_weight(k, fk, n_tex, 2.236068);
        if (wk > 0.0) {
            var sk = s;
            if (k > 0u) {
                sk = hash_seed(s, k);
            }
            let n = col_tilted(sk, k, u, v, fk) * COL_SQRT2;
            acc = acc + (a * wk) * n;
        }
        full = full + a;
        a = a * COL_GAIN;
    }
    if (octaves <= COL_COARSE) {
        coarse = acc;
    }
    return vec2<f32>(acc / full, coarse / full);
}

fn sp_smooth01(x: f32) -> f32 {
    let t = clamp(x, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn sp_finger_octave(sf: u32, u: f32, v: f32, across: u32, along: u32) -> f32 {
    var f = vec2<u32>(along, across);
    if (params.vertical == 1u) {
        f = vec2<u32>(across, along);
    }
    let o = noise_lattice_offset(sf);
    let c = vec2<f32>(u * f32(f.x) + o.x, v * f32(f.y) + o.y);
    return noise_value_at(sf, c, f, 0u);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let s = params.seed_hash;
    let u = (f32(gid.x) + 0.5) / f32(ctx.size.x);
    let v = (f32(gid.y) + 0.5) / f32(ctx.size.y);
    let nf = u32(params.nf);
    let na = u32(params.na);
    let fr = 0.55 * sp_finger_octave(hash_seed(s, 0xF1u), u, v, nf, na)
           + 0.45 * sp_finger_octave(hash_seed(s, 0xF2u), u, v, max(nf / 4u, 1u), na);
    let f = sp_smooth01((fr - 0.15) / 0.7);
    var Lp = params.length * (1.0 - params.fingers * f);
    if (params.has_length_by == 1u) {
        Lp = Lp * clamp(textureLoad(length_by, p, 0).r, 0.0, 1.0);
    }
    Lp = max(Lp, 1e-3);
    let steps = clamp(i32(ceil(params.length)), 1, 256);
    let a = params.angle * 0.017453292;
    let d = vec2<f32>(cos(a), sin(a));
    let stp = params.length / f32(steps);
    var e = max(-1.0, (2.0 * textureLoad(source, p, 0).r - 1.0) - 0.0 / Lp);
    for (var k = 1; k <= steps; k++) {
        let sk = f32(k) * stp;
        // n is the render size, a power of two (as in smear)
        let x = sample_off_p2(source, p, d * (-sk), n).r;
        e = max(e, (2.0 * x - 1.0) - sk / Lp);
    }
    let N = col_edge_noise2(hash_seed(s, 0xEDu), u, v, u32(params.nb), min(ctx.size.x, ctx.size.y), 7u);
    let gate = clamp(2.0 * e + 1.0, 0.0, 1.0);
    let amp = params.edge * 0.6;
    let G = e + amp * N.x * gate;
    var tail = clamp(e, 0.0, 1.0);
    if (params.falloff != 0.0) {
        if (tail > 0.0) {
            tail = pow(tail, params.falloff);
        } else {
            tail = 0.0;
        }
    } else {
        tail = select(0.0, 1.0, e > 0.0);
    }
    textureStore(out_field, p, gray4(G));
    textureStore(out_field_s, p, gray4(e + amp * N.y * gate));
    textureStore(out_out, p, gray4(tail * clamp(0.5 + G * Lp, 0.0, 1.0)));
}
