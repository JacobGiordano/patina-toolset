// trickle, pass 2 (draw): per texel, the runs of the lanes within reach, from the walk's (D, Lr)
// table. Mirror and full description: draw() in patina/tex/reference/trickle.py.
// The lane helpers (tr_*) are the same as in trickle_walk.wgsl.

// #include "lib/fractal.wgsl"

fn tr_smooth(f: f32) -> f32 {
    return f * f * (3.0 - 2.0 * f);
}

fn tr_vn1(s: u32, k: u32, tf: f32, cells: u32) -> f32 {
    let x = tf * f32(cells);
    let i = floor(x);
    let f = x - i;
    let ii = u32(i32(i));
    let a = u01(hash2(s, k, ii % cells));
    let b = u01(hash2(s, k, (ii + 1u) % cells));
    return a + (b - a) * tr_smooth(f);
}

fn tr_vn2(s: u32, uf: f32, tf: f32, nu: u32, nt: u32) -> f32 {
    let x = uf * f32(nu);
    let y = tf * f32(nt);
    let ix = floor(x);
    let iy = floor(y);
    let fx = tr_smooth(x - ix);
    let fy = tr_smooth(y - iy);
    let x0 = u32(i32(ix)) % nu;
    let x1 = (u32(i32(ix)) + 1u) % nu;
    let y0 = u32(i32(iy)) % nt;
    let y1 = (u32(i32(iy)) + 1u) % nt;
    let a = u01(hash2(s, x0, y0));
    let b = u01(hash2(s, x1, y0));
    let c = u01(hash2(s, x0, y1));
    let d = u01(hash2(s, x1, y1));
    let top = a + (b - a) * fx;
    let bot = c + (d - c) * fx;
    return top + (bot - top) * fy;
}

// random number i of lane k; e = 0: one for the lane, tr_key(): one for each run it sends
fn tr_lane_rand(s: u32, i: u32, k: u32, e: u32) -> f32 {
    return u01(hash2(hash_seed(s, i), k, e));
}

// rough: which stretch of the lane (16 per tile, shifted per lane) a run leaving at tf belongs to
fn tr_key(s: u32, k: u32, tf: f32) -> u32 {
    if (params.rough <= 0.0) { return 0u; }
    return u32(floor(tf * 16.0 + tr_lane_rand(s, 12u, k, 0u))) + 1u;
}

fn tr_centre(s: u32, k: u32, tf: f32) -> f32 {
    let n = u32(params.n_lanes);
    let jit = (tr_lane_rand(s, 2u, k, 0u) - 0.5) * 0.7;
    let uf = (f32(k) + 0.5) / f32(n);
    let shared_m = tr_vn2(hash_seed(s, 6u), uf, tf, max(n / 3u, 1u), 4u);
    let own = tr_vn1(hash_seed(s, 7u), k, tf, 32u);
    var m = 0.65 * (2.0 * shared_m - 1.0) + 0.35 * (2.0 * own - 1.0);
    if (params.rough > 0.0) {
        m = m + params.rough * 0.4 * (2.0 * tr_vn1(hash_seed(s, 13u), k, tf, 110u) - 1.0);
    }
    let base = params.lane_w * ((f32(k) + 0.5) + jit);
    return base + params.meander * m;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let w = i32(ctx.size.x);
    let h = i32(ctx.size.y);
    var a = p.x;
    var t = p.y;
    var na = w;
    var nt = h;
    if (params.direction == 1u) {
        t = (h - 1) - p.y;
    } else if (params.direction == 2u) {
        a = p.y;
        t = p.x;
        na = h;
        nt = w;
    } else if (params.direction == 3u) {
        a = p.y;
        t = (w - 1) - p.x;
        na = h;
        nt = w;
    }
    let s = params.seed_hash;
    let n = params.n_lanes;
    let ac = f32(a) + 0.5;
    let tf = (f32(t) + 0.5) / f32(nt);
    let kc = i32(floor(ac / params.lane_w));
    var fray = 0.0;
    if (params.rough > 0.0) {   // one noise per texel, drawn out along the flow, for the edges of all runs
        let fa = clamp(i32(floor(f32(na) / params.width * 0.7 + 0.5)), 4, 512);
        var f = vec2<i32>(fa, max(fa / 4, 2));
        if (params.direction >= 2u) { f = f.yx; }
        fray = params.rough * 2.2 * fr_noise2(hash_seed(s, 17u), (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(ctx.size), f, 4, 0.7, f32(w));
    }
    var acc = 1.0;
    var acch = 1.0;
    var best = 0.0;
    var along = 0.0;
    var best_id = 0u;
    for (var j = -params.nscan; j <= params.nscan; j++) {
        let k = u32(wrap_coord(kc + j, n));
        let tab = textureLoad(runs, vec2<i32>(i32(k), t), 0);
        let D = tab.x;
        let Lr = tab.y;
        if (D < 1.0) {
            continue;
        }
        let te = wrap_coord(t - i32(D), nt);
        let e = tr_key(s, k, (f32(te) + 0.5) / f32(nt));
        let c = tr_centre(s, k, tf);
        var d = ac - c;
        d = d - f32(na) * floor(d / f32(na) + 0.5);
        var ad = abs(d);
        let sr = clamp(D / max(Lr, 1.0), 0.0, 1.0);
        let g = tr_smooth(clamp(sr / max(params.fade_in, 1e-4), 0.0, 1.0));
        let wf = 1.0 - 0.6 * params.variation * tr_lane_rand(s, 3u, k, e);
        let sf = 1.0 - 0.7 * params.variation * tr_lane_rand(s, 4u, k, e);
        var wob = 1.0 + 0.35 * params.variation * (2.0 * tr_vn1(hash_seed(s, 8u), k, tf, 24u) - 1.0);
        if (params.rough > 0.0) {   // beads and narrow places
            wob = wob + params.rough * (0.24 * (2.0 * tr_vn1(hash_seed(s, 14u), k, tf, 70u) - 1.0) + 0.12 * (2.0 * tr_vn1(hash_seed(s, 15u), k, tf, 230u) - 1.0));
        }
        let wid = params.width * wf * wob * (0.3 + 0.7 * g) * (1.0 - params.taper * sr);
        let hw = 0.5 * wid;
        let hwe = max(hw, 0.75);
        var fade = 1.0;
        if (params.falloff != 0.0) {
            let b = 1.0 - sr;
            if (b > 0.0) {
                fade = pow(b, params.falloff);
            } else {
                fade = 0.0;
            }
        }
        var st = sf * fade * (0.25 + 0.75 * g);
        if (params.rough > 0.0) {   // dried in patches; frayed sides
            st = min(st * (1.0 + params.rough * (0.45 - 0.9 * tr_vn1(hash_seed(s, 16u), k, tf, 48u))), 1.0);
            st = st * tr_smooth(min(Lr / (2.0 * params.width), 1.0));    // no runs shorter than they are wide
            ad = max(ad + hwe * fray, 0.0);
        }
        let q = clamp((hwe - ad) / (0.6 * hwe), 0.0, 1.0);
        let v = st * (hw / hwe) * tr_smooth(q);
        let hh = max(hw * params.halo, 1.0);
        if (params.rough > 0.0) { ad = abs(d) + 0.6 * hh * fray; }
        let qh = clamp((hh - ad) / (0.6 * hh), 0.0, 1.0);
        let vh = st * tr_smooth(qh);
        acc = acc * (1.0 - v);
        acch = acch * (1.0 - vh);
        if (v > best) {
            best = v;
            along = sr;
            best_id = k + 1u;
        }
    }
    textureStore(out_out, p, gray4(1.0 - acc));
    textureStore(out_halo, p, gray4(1.0 - acch));
    textureStore(out_along, p, gray4(along));
    textureStore(out_id, p, vec4<u32>(best_id, 0u, 0u, 0u));
}
