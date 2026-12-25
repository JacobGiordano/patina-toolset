// colonies, pass 1: the signed patch field H (0 on the outline), the id and random value of
// the strongest colony, its radial position and the interior detail. In split mode (cover,
// porosity, cushions) field / field_s hold A and As and aux (B, strongest cone, merged cones F) for the apply
// pass, which sets the outline level. Mirror and full description: colonies_field() in
// patina/tex/reference/colonies.py.
// #include "lib/grain.wgsl"

const COL_T0: f32 = 0.35;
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

fn col_edge_noise2(s: u32, u: f32, v: f32, nb: u32, n_tex: u32, octaves: u32, rough: f32) -> vec2<f32> {
    var acc = 0.0;
    var coarse = 0.0;
    var full = 0.0;
    var a = 1.0;
    var count = octaves;
    if (rough > 0.0) { count = 11u; }          // down to the texel at any size, louder than the big bays
    for (var k = 0u; k < count; k++) {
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
            var g = a;
            if (rough > 0.0 && k >= COL_COARSE) {
                g = a * (1.0 + rough * f32(min(k, 5u) - 2u));
            }
            acc = acc + (g * wk) * n;
        }
        if (k < octaves) {
            full = full + a;
        }
        a = a * COL_GAIN;
    }
    if (octaves <= COL_COARSE) {
        coarse = acc;
    }
    return vec2<f32>(acc / full, coarse / full);
}

fn col_edge_noise(s: u32, u: f32, v: f32, nb: u32, n_tex: u32, octaves: u32) -> f32 {
    return col_edge_noise2(s, u, v, nb, n_tex, octaves, 0.0).x;
}

fn col_smooth01(x: f32) -> f32 {
    let t = clamp(x, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// The interior of a rough patch: grains with crooked borders and a crease between them, plates split by cracks
// that open and close, a surface of its own down to the texel.
fn col_interior_rough(si: u32, uv: vec2<f32>, ng: i32, k: f32, W: f32) -> f32 {
    let fine = fr_noise(hash_seed(si, 0x91u), uv, 3 * ng, 8, 0.75, W);
    let broad = fr_noise(hash_seed(si, 0x92u), uv, max(ng / 4, 1), 9, 0.6, W);
    if (params.texture == 2u) {
        return clamp(0.5 + broad + 0.3 * k * fine, 0.0, 1.0);
    }
    let o = noise_lattice_offset(si);
    let g = gr_cell(si, uv * f32(ng) + o + gr_bend(si, uv, ng, k, W), ng);
    let m = min(k, 1.0);
    var pat: f32;
    var mean: f32;
    if (params.texture == 0u) {
        let dome = clamp(1.0 - g.x * 1.3, 0.0, 1.0);
        pat = (0.35 * dome + 0.65 * g.y * (0.5 + 0.5 * dome)) * (1.0 - 0.6 * m * (1.0 - fr_smooth(0.0, 0.25, g.z)));
        mean = 0.39 - 0.08 * m;
    } else if (params.texture == 1u) {
        let gap = max(0.035 + 0.25 * k * broad, 0.0);
        pat = fr_smooth(gap, gap + 0.10, g.z + 0.12 * k * fine) * (0.55 + 0.45 * g.y);
        mean = 0.565 - 0.03 * m;
    } else {
        pat = clamp(1.0 - g.x * 1.6, 0.0, 1.0) * (0.55 + 0.45 * g.y);
        mean = 0.27;
    }
    var loud = 0.9;
    if (params.texture == 3u) { loud = 1.8; }
    pat = clamp(pat * (1.0 + loud * k * fine), 0.0, 1.0);
    let wgt = clamp(0.5 * (W / f32(ng)) - 1.0, 0.0, 1.0);
    var res = mean + (pat - mean) * wgt;
    if (params.texture == 3u) {
        res = clamp(res * (1.0 + 1.8 * broad) + 0.5 * broad + 0.1, 0.0, 1.0);
    }
    return res;
}

fn col_interior(s: u32, u: f32, v: f32, n_tex: u32) -> f32 {
    let si = hash_seed(s, 0x1A7u);
    let ng = u32(params.ng);
    if (params.rough > 0.0) {
        return col_interior_rough(si, vec2<f32>(u, v), i32(ng), 2.0 * params.rough, f32(n_tex));
    }
    if (params.texture == 2u) {
        return 0.5 + 0.5 * col_edge_noise(si, u, v, max(ng / 4u, 1u), n_tex, 3u);
    }
    let o = noise_lattice_offset(si);
    let c = vec2<f32>(u * f32(ng) + o.x, v * f32(ng) + o.y);
    let r = noise_worley_at(si, c, i32(ng), 0.9, 0u);
    var pat: f32;
    var mean: f32;
    if (params.texture == 0u) {
        let dome = clamp(1.0 - r.x * 1.3, 0.0, 1.0);
        pat = clamp(0.35 * dome + 0.65 * r.z * (0.5 + 0.5 * dome), 0.0, 1.0);
        mean = 0.39;
    } else if (params.texture == 1u) {
        let plate = col_smooth01(((r.y - r.x) - 0.04) / 0.16);
        pat = plate * (0.55 + 0.45 * r.z);
        mean = 0.565;
    } else {
        // tufted: small domed tips of random tone with dark gaps, on soft lumps
        let tip = clamp(1.0 - r.x * 1.6, 0.0, 1.0);
        pat = tip * (0.55 + 0.45 * r.z);
        mean = 0.3;
    }
    // band limit: cells under 4 texels fade to the pattern's mean (none left at 2 texels)
    let wgt = clamp(0.5 * (f32(n_tex) / f32(ng)) - 1.0, 0.0, 1.0);
    var res = mean + (pat - mean) * wgt;
    if (params.texture == 3u) {
        let lump = col_edge_noise(hash_seed(si, 0x70u), u, v, max(ng / 4u, 1u), n_tex, 3u);
        res = clamp(res * (1.0 + 0.9 * lump) + 0.25 * lump + 0.1, 0.0, 1.0);
    }
    return res;
}

// cells across and down of level L: n0 * 2^L, divided by the stretch along its axis
fn col_cells(n0: u32, L: u32) -> vec2<u32> {
    let nL = n0 << L;
    let short = max(1u, nL / u32(params.div));
    if (params.axis == 0u) {
        return vec2<u32>(short, nL);
    }
    return vec2<u32>(nL, short);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let W = ctx.size.x;
    let Hh = ctx.size.y;
    let s = params.seed_hash;
    let u = (f32(gid.x) + 0.5) / f32(W);
    let v = (f32(gid.y) + 0.5) / f32(Hh);
    let n0 = u32(params.n0);
    let nb = u32(params.nb);
    let sw = hash_seed(s, 0x3Au);
    var lob = params.lobes * 0.5;
    if (params.form == 1u) {
        lob = lob * 0.3;                 // rosettes: round, the lobes are radial
    }
    let amp = params.lobes * 0.45;
    var prod = 1.0;
    var best = 0.0;
    var ident = 0u;
    var rand = 0.0;
    var base_id = 0u;
    var row0 = 0u;
    for (var L = 0u; L < u32(params.levels); L++) {
        let nL = n0 << L;
        let nc = col_cells(n0, L);
        let sL = hash_seed(s, 0x51u + L);
        let RL = params.size * (1.0 / f32(1u << L));
        let fw = min(nb << L, 256u);
        let swL = hash_seed(sw, L);
        let aw = lob * RL;
        var bent = vec2<f32>(0.0, 0.0);
        var twist = 0.0;
        if (params.rough > 0.0) {
            // smaller lobes on the big ones, bent rosette lobes
            let uv = vec2<f32>(u, v);
            let k = 2.0 * params.rough;
            bent = 0.35 * k * RL * vec2<f32>(fr_noise(hash_seed(swL, 2u), uv, 4 * i32(fw), 3, 0.6, f32(W)),
                                             fr_noise(hash_seed(swL, 3u), uv, 4 * i32(fw), 3, 0.6, f32(W)));
            twist = 0.9 * k * fr_noise(hash_seed(swL, 4u), uv, 2 * i32(fw), 2, 0.5, f32(W));
        }
        let wu = u + aw * (col_tilted(swL, 0u, u, v, fw) * COL_SQRT2);
        let wv = v + aw * (col_tilted(hash_seed(swL, 1u), 1u, u, v, fw) * COL_SQRT2);
        let cu = (wu + bent.x) * f32(nc.x);
        let cv = (wv + bent.y) * f32(nc.y);
        let iu = floor(cu);
        let iv = floor(cv);
        let fu = cu - iu;
        let fv = cv - iv;
        let ci = vec2<i32>(i32(iu), i32(iv));
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let cx = u32(wrap_coord(ci.x + dx, i32(nc.x)));
                let cy = u32(wrap_coord(ci.y + dy, i32(nc.y)));
                var qx: u32;
                var qy: u32;
                var kept: bool;
                if (params.has_density == 1u) {
                    // the centre placed by density and the keep decision (colonies_centres.wgsl)
                    let c = textureLoad(centres, vec2<i32>(i32(cx), i32(row0 + cy)), 0);
                    qx = u32(c.x);
                    qy = u32(c.y);
                    kept = c.z > 0.5;
                } else {
                    let hh = hash3(sL, cx, cy, 0u);
                    qx = hh >> 24u;
                    qy = lowbias32(hh) >> 24u;
                    kept = u01(hash3(sL, cx, cy, 1u)) < params.keep;
                }
                let jx = (f32(qx) + 0.5) / 256.0;
                let jy = (f32(qy) + 0.5) / 256.0;
                let rad = (RL * (0.5 + 0.5 * u01(hash3(sL, cx, cy, 2u)))) * params.reach;
                var c = 0.0;
                if (kept) {
                    // distances in cells of the unstretched level: a stretched cell is longer
                    let ddx = ((f32(dx) + jx) - fu) / f32(nL);
                    let ddy = ((f32(dy) + jy) - fv) / f32(nL);
                    var d = sqrt(ddx * ddx + ddy * ddy);
                    if (params.form == 1u) {
                        // radial lobes: 7..14 per colony, rounded tips and notches between
                        // them, their lengths uneven (a second set of 3 more lobes)
                        let hk = hash3(sL, cx, cy, 4u);
                        let kk = 7.0 + f32(hk >> 29u);
                        let ph = u01(hash3(sL, cx, cy, 5u)) * 6.2831855;
                        let ph2 = u01(hk) * 6.2831855;
                        let ang = atan2(ddy, ddx) + twist;
                        let l1 = abs(cos(0.5 * (kk * ang + ph)));
                        let l2 = abs(cos(0.5 * ((kk + 3.0) * ang + ph2)));
                        let lobe = 0.65 * l1 + 0.35 * l2;
                        d = d / ((1.0 - amp) + amp * lobe);
                    }
                    c = max(1.0 - d / rad, 0.0);
                }
                prod = prod * (1.0 - c);
                if (c > best) {
                    best = c;
                    ident = (1u + base_id) + cy * nc.x + cx;
                    rand = u01(hash3(sL, cx, cy, 3u));
                }
            }
        }
        base_id = base_id + nc.x * nc.y;
        row0 = row0 + nc.y;
    }
    let F = 1.0 - prod;
    let n_tex = min(W, Hh);
    var fray = params.rough;
    if (params.form == 1u) { fray = 0.4 * fray; }          // a rosette keeps its lobes
    let N = col_edge_noise2(hash_seed(s, 0xEDu), u, v, nb, n_tex, 7u, fray);
    let gate = clamp(F / COL_T0, 0.0, 1.0);
    let e = params.edge * 0.9;
    textureStore(out_id, p, vec4<u32>(ident, 0u, 0u, 0u));
    textureStore(out_random, p, gray4(rand));
    textureStore(out_interior, p, gray4(col_interior(s, u, v, n_tex)));
    if (params.split == 1u) {
        // A - t0 B is H: t = t0 + follow (1 - d)(1 - t0) = 1 - (1 - t0) B
        var Fe = F + e * N.x * gate;
        var Fs = F + e * N.y * gate;
        var B = 1.0;
        if (params.has_density == 1u) {
            let fd = params.follow * (1.0 - clamp(textureLoad(density, p, 0).r, 0.0, 1.0));
            Fe = Fe - fd;
            Fs = Fs - fd;
            B = 1.0 - fd;
        }
        textureStore(out_field, p, gray4(Fe));
        textureStore(out_field_s, p, gray4(Fs));
        textureStore(out_aux, p, vec4<f32>(B, best, F, 1.0));
        textureStore(out_radial, p, gray4(0.0));
        return;
    }
    var t = params.t0;
    if (params.has_density == 1u) {
        let dp = clamp(textureLoad(density, p, 0).r, 0.0, 1.0);
        t = params.t0 + params.follow * (1.0 - dp) * (1.0 - params.t0);
    }
    textureStore(out_field, p, gray4((F + e * N.x * gate) - t));
    textureStore(out_field_s, p, gray4((F + e * N.y * gate) - t));
    textureStore(out_radial, p, gray4(clamp((1.0 - F) / max(1.0 - t, 1e-6), 0.0, 1.0)));
}
