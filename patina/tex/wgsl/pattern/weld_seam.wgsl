// weld_seam: weld beads along straight seams: overlapping puddles (ripples), undercut toes, a ragged
// heat halo. Mirror and full description: patina/tex/reference/weld_seam.py.
// table: row 0 = (copies, halo noise cells, bead noise cells, spatter cells); per copy (start xy, direction xy), (length, ripples,
// endless, seam number). Lengths in params arrive in texels.
// #include "lib/fractal.wgsl"

const PLATE: f32 = 0.25;
const SLOW: f32 = 0.16;

fn ws_smooth(x: f32) -> f32 {
    return fade_cubic(clamp(x, 0.0, 1.0));
}

// Smooth (cubic B-spline) 1D noise, about -0.7..0.7, at x (cells), period n, stream k.
fn ws_slow(key: u32, k: u32, x: f32, n: i32) -> f32 {
    let i = floor(x);
    let w = noise_bspline_w(x - i);
    var acc = 0.0;
    for (var j = 0; j < 4; j++) {
        acc = acc + w[j] * u01(hash2(key, k, u32(wrap_coord(i32(i) + j - 1, n))));
    }
    return 2.0 * acc - 1.0;
}

// 1D value noise in [0, 1) at x (cells), period n, stream k.
fn ws_value(key: u32, k: u32, x: f32, n: i32) -> f32 {
    let i = floor(x);
    let a = u01(hash2(key, k, u32(wrap_coord(i32(i), n))));
    let b = u01(hash2(key, k, u32(wrap_coord(i32(i) + 1, n))));
    return a + (b - a) * fade_quintic(x - i);
}

fn ws_crease(key: u32, k: i32, n: i32, jit: f32) -> f32 {
    return f32(k) + jit * (u01(hash2(key, 31u, u32(wrap_coord(k, n)))) - 0.5);
}

struct Ripple {
    t: f32,        // 0..1 between the creases around q
    k: i32,        // ripple number
};

// The last puddle of a seam with ends runs on for `tail` ripples.
fn ws_ripple(key: u32, q: f32, n: i32, endless: bool, tail: f32, jit: f32) -> Ripple {
    let k0 = i32(floor(q));
    var k = k0 - 1;
    if (q >= ws_crease(key, k0 + 1, n, jit)) {
        k = k0 + 1;
    } else if (q >= ws_crease(key, k0, n, jit)) {
        k = k0;
    }
    if (!endless) { k = min(k, n); }
    let lo = ws_crease(key, k, n, jit);
    var span = ws_crease(key, k + 1, n, jit) - lo;
    if (!endless && k == n) { span = tail; }
    return Ripple(clamp((q - lo) / span, 0.0, 1.0), k);
}

// 0 at both creases, 1 at the top, which lies nearer to the crease behind.
fn ws_arch(t: f32) -> f32 {
    let u = 1.8 * t / (1.0 + 0.8 * t);
    return 4.0 * u * (1.0 - u);
}

// Where the welder stopped and went on: x = the crater left at the stop, y = the lump of the new start. ds: half widths
// past the stop.
fn ws_restart(key: u32, x: f32, n: i32, endless: bool, scale: f32, bow: f32) -> vec2<f32> {
    let i0 = i32(floor(x));
    var o = vec2<f32>(0.0);
    for (var i = i0 - 1; i <= i0 + 1; i++) {
        if (!endless && (i < 0 || i >= n)) { continue; }
        let w = u32(wrap_coord(i, n));
        if (u01(hash2(key, 42u, w)) >= 0.75) { continue; }
        let ds = (x - f32(i) - 0.2 - 0.6 * u01(hash2(key, 41u, w))) * scale + bow;
        let a = (ds + 1.0) / 0.7;
        let b = (ds - 0.7) / 0.9;
        o = max(o, vec2<f32>(exp(-a * a), exp(-b * b)) * (0.4 + 0.6 * u01(hash2(key, 43u, w))));
    }
    return o;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let W = f32(ctx.size.x);
    let pos = texel_uv(gid.xy, ctx.size);
    let s0 = hash_seed(ctx.seed, params.seed);
    let hw0 = 0.5 * params.width;
    let rd = params.ripple_depth;
    let tw = 0.22 * hw0;
    let tw1 = max(tw, 1.0);
    // how far from its line a seam can draw anything
    var far = hw0 * (1.0 + 0.75 * params.width_var + 0.6 * params.rough) + 1.3 * params.wander
              + max(tw + 1.0, 1.5 * params.halo_width) + 2.0;
    if (params.spatter > 0.0) { far = max(far, 5.5 * hw0 + 2.0); }
    // rough: noises of the size of the bead, the same for all seams (weld_seam.py, "rough")
    let kw = 2.0 * params.rough;
    let kc = min(kw, 1.0);
    let jit = 0.3 + 0.3 * kc;
    var have = false;
    var nz = vec4<f32>(0.0);                                 // edge, crown, ripples, scale

    var top = 0.0;
    var bead = 0.0;
    var toe = 0.0;
    var e_halo = 1e9;      // texels to the nearest bead's edge
    let copies = i32(table[0].x);
    for (var m = 0; m < copies; m++) {
        let a = table[1 + 2 * m];
        let b = table[2 + 2 * m];
        let r = pos - a.xy;
        let s = r.x * a.z + r.y * a.w;
        var c = (r.y * a.z - r.x * a.w) * W;
        let len = b.x;
        let endless = b.z > 0.5;
        if (abs(c) > far) { continue; }
        if (!endless && (s * W < -far || (s - len) * W > far)) { continue; }
        if (kw > 0.0 && !have) {
            have = true;
            let bn = i32(table[0].z);
            nz = vec4<f32>(fr_noise(hash_seed(s0, 80u), pos, bn, 8, 0.55, W), fr_noise(hash_seed(s0, 81u), pos, bn, 7, 0.45, W),
                           fr_noise(hash_seed(s0, 82u), pos, 2 * bn, 6, 0.42, W), fr_noise(hash_seed(s0, 83u), pos, 5 * bn, 7, 0.75, W));
        }
        if (params.spatter > 0.0) {
            // drops of metal thrown out of the puddle, thinning out away from the seam
            let sn = table[0].w;
            let cell = floor(pos * sn);
            for (var gy = -1; gy <= 1; gy++) {
                for (var gx = -1; gx <= 1; gx++) {
                    let g = cell + vec2<f32>(f32(gx), f32(gy));
                    let h = hash2(hash_seed(s0, 84u), u32(wrap_coord(i32(g.x), i32(sn))), u32(wrap_coord(i32(g.y), i32(sn))));
                    let o = (g + vec2<f32>(u01(hash2(h, 1u, 0u)), u01(hash2(h, 2u, 0u))) - pos * sn) / sn;
                    let cb = c + (o.y * a.z - o.x * a.w) * W;
                    let sb = s + o.x * a.z + o.y * a.w;
                    var away = abs(cb);
                    if (!endless) {
                        let over = max(max(-sb, sb - len), 0.0) * W;
                        away = sqrt(cb * cb + over * over);
                    }
                    let t = away / hw0 - 1.0;
                    if (t < 0.35 || t > 4.2 || u01(hash2(h, 0u, 0u)) >= 0.7 * params.spatter * exp(-0.8 * t)) { continue; }
                    let u = u01(hash2(h, 3u, 0u));
                    let rad = hw0 * (0.04 + 0.16 * u * u * u);
                    let wide = max(rad, 0.75);
                    let dist = length(o) * W * (1.0 + 1.2 * nz.x);
                    let share = (rad / wide) * (rad / wide);
                    top = max(top, sqrt(max(1.0 - (dist / wide) * (dist / wide), 0.0)) * min(0.9 * rad / hw0, 1.0) * share);
                    bead = max(bead, clamp(wide - dist + 0.5, 0.0, 1.0) * share);
                }
            }
        }
        let key = hash_seed(s0, u32(b.w));
        let n = i32(b.y);
        let cells = i32(max(floor(len / SLOW + 0.5), 2.0));
        let x1 = s / len * f32(cells);
        let p1 = s / len * b.y;
        let spacing = len * W / b.y;                            // texels per ripple
        c = c - params.wander * (ws_slow(key, 1u, x1, cells) + 0.3 * ws_slow(key, 2u, x1 * 2.0, 2 * cells));
        // the puddle's half width, pinched at the creases
        let pinch = 1.0 - ws_arch(ws_ripple(key, p1, n, endless, 1.0, jit).t);
        let fade = clamp(spacing / 2.5 - 0.6, 0.0, 1.0);        // ripples under 4 texels fade out
        var hw = hw0 * (1.0 + params.width_var * (0.6 * ws_slow(key, 3u, x1 * 2.0, 2 * cells)
                                                  + 0.3 * (ws_value(key, 4u, p1, n) - 0.5)))
                 * (1.0 - 0.09 * rd * fade * pinch);
        var rs = vec2<f32>(0.0);
        if (kw > 0.0) {
            let rn = max(i32(floor(len * W / (18.0 * hw0) + 0.5)), 1);
            let xs = min(c * c / (hw * hw), 1.0);
            rs = ws_restart(key, s / len * f32(rn), rn, endless, len * W / f32(rn) / hw0, 0.6 * (1.0 - xs)) * kc;
            hw = hw * (1.0 + 0.32 * kw * nz.x + 0.1 * rs.y);
        }
        let side = select(0u, 1u, c < 0.0);
        var d = abs(c);
        if (!endless) {
            let over = max(max(-s, s - len), 0.0) * W;
            d = sqrt(c * c + over * over);
        }
        let x = min(d / hw, 1.0);
        let x2 = x * x;
        var bow = 0.9 * hw / spacing;
        var bent = 0.0;
        if (kw > 0.0) {                                         // arcs lean, open and close, and are crooked
            bow = bow * (1.0 + 0.45 * kw * ws_slow(key, 7u, x1 * 5.0, 5 * cells));
            bent = kw * (0.3 * bow * ws_slow(key, 8u, x1 * 4.0, 4 * cells) * clamp(c / hw, -1.0, 1.0) + 0.15 * hw / spacing * nz.z);
        }
        let rp = ws_ripple(key, p1 + bow * (1.0 - x2) + bent, n, endless, 2.0 * bow + 1.0, jit);
        let arch = ws_arch(rp.t);
        let flat_ = arch + (1.0 - (1.0 - arch) * (1.0 - arch) * (1.0 - arch) - arch) * 0.6 * kc;   // broad puddles, narrow creases
        var up = flat_ * (0.75 + 0.25 * u01(hash2(key, 32u, u32(wrap_coord(rp.k, n)))));
        up = 0.6 + (up - 0.6) * fade;
        var crown = 1.0 - 0.5 * x2 - 0.5 * x2 * x2;
        var deep = rd;
        if (kw > 0.0) {
            let u = u01(hash2(key, 33u, u32(wrap_coord(rp.k, n))));
            deep = clamp(rd * (1.0 + kc * (1.1 * u * u - 0.65)) * (1.0 + 0.6 * kw * ws_slow(key, 9u, x1 * 5.0, 5 * cells)), 0.0, 1.0);
            crown = crown * clamp(1.0 - 0.10 * kw + 0.55 * kw * nz.y + 0.12 * kw * nz.w + 0.25 * rs.y - 0.5 * rs.x, 0.0, 1.0);
        }
        let e = d - hw;                                         // texels outside the bead's edge
        var groove = 0.0;
        if (e >= 0.0) {
            groove = 1.0 - ws_smooth(e / tw1);
        } else {
            groove = 1.0 - ws_smooth(-e / (0.45 * tw1));
        }
        groove = groove * (tw / tw1) * (0.5 + 0.5 * ws_value(key, 5u + side, x1 * 6.0, 6 * cells));
        if (kw > 0.0) { groove = groove * clamp(1.0 - 0.15 * kw + 1.4 * kw * nz.y, 0.0, 1.0); }
        top = max(top, crown * (1.0 - 0.6 * deep * (1.0 - up)));
        bead = max(bead, clamp(0.5 - e, 0.0, 1.0));
        toe = max(toe, groove);
        e_halo = min(e_halo, max(e, 0.0));
    }
    toe = toe * (1.0 - top);

    var halo = 0.0;
    if (params.halo_width > 0.0 && e_halo < 1.5 * params.halo_width) {
        // the ragged edge: one field for all seams
        var rag = 0.0;
        var amp = 1.0;
        var total = 0.0;
        for (var o = 0u; o < 3u; o++) {
            let f = u32(table[0].y) << o;
            let wo = clamp(1.5 - f32(f) / W, 0.0, 1.0);
            if (wo > 0.0) {
                let v = noise_value_at(hash_seed(s0, 70u + o), pos * f32(f), vec2<u32>(f, f), 2u);
                rag = rag + amp * wo * (v - 0.5);
            }
            total = total + amp;
            amp = amp * 0.7;
        }
        rag = rag / total;
        if (kw > 0.0) { rag = rag + 0.8 * kc * fr_noise(hash_seed(s0, 75u), pos, 4 * i32(table[0].y), 7, 0.7, W); }
        let e2 = e_halo / params.halo_width;
        halo = ws_smooth((1.15 * (1.0 - e2) + 1.7 * rag - 0.25) * 2.0) * (1.0 - ws_smooth((e2 - 1.0) * 2.0))
               * (1.0 - 0.4 * min(e2, 1.0));
    }
    let p = vec2<i32>(gid.xy);
    textureStore(out_height, p, gray4(PLATE + (1.0 - PLATE) * top - PLATE * params.undercut * toe));
    textureStore(out_bead, p, gray4(bead));
    textureStore(out_toe, p, gray4(toe));
    textureStore(out_halo, p, gray4(halo * (1.0 - bead)));
}
