// wood_grain: timber as a cut through a log: growth rings, fibres, pores, knots and drying checks, all
// hashed per board. Mirror and full description: patina/tex/reference/wood_grain.py.
// params.knot_size arrives in texels; params.direction: 0 auto, 1 along x, 2 along y.
// #include "lib/fractal.wgsl"

const TAU: f32 = 6.2831853;
const KNOT_CELLS: i32 = 5;
const KNOT_REACH: f32 = 0.105;      // tile widths
const OCTAVES: u32 = 6u;            // of fibres, as far as the texels allow
const ASPECT = array<i32, 6>(24, 20, 15, 11, 9, 8);      // length for width, per octave
const TAPS: i32 = 4;
const LATE_MEAN: f32 = 0.27;        // mean of the late wood profile over a year

fn wg_u(key: u32, k: u32) -> f32 {
    return u01(hash2(key, k, 0u));
}

fn wg_smooth(x: f32) -> f32 {
    return fade_cubic(clamp(x, 0.0, 1.0));
}

fn wg_wrap(i: f32, n: i32) -> u32 {
    return u32(wrap_coord(i32(i), n));
}

// 1D value noise in [0, 1) at x (cells), period n cells, stream k.
fn wg_vn1(key: u32, k: u32, x: f32, n: i32) -> f32 {
    let i = floor(x);
    let t = fade_quintic(x - i);
    let a = u01(hash2(key, k, wg_wrap(i, n)));
    let b = u01(hash2(key, k, wg_wrap(i + 1.0, n)));
    return a + (b - a) * t;
}

fn wg_column(key: u32, col: f32, a: f32, nc: i32, na: i32) -> f32 {
    let i = wg_wrap(col, nc);
    let x = a + u01(hash3(key, i, 0u, 7u));
    let j = floor(x);
    let t = fade_quintic(x - j);
    let v0 = u01(hash3(key, i, wg_wrap(j, na), 1u));
    let v1 = u01(hash3(key, i, wg_wrap(j + 1.0, na), 1u));
    return v0 + (v1 - v0) * t;
}

// Value noise of nc cells across (each column with its own shift along) and na along.
fn wg_streaks(key: u32, c: f32, a: f32, nc: i32, na: i32) -> f32 {
    let ic = floor(c);
    let v0 = wg_column(key, ic, a, nc, na);
    let v1 = wg_column(key, ic + 1.0, a, nc, na);
    return v0 + (v1 - v0) * fade_quintic(c - ic);
}

// Share of a texel at distance d (texels) from the middle of a line 2 half wide.
fn wg_cover(half_w: f32, d: f32) -> f32 {
    return clamp(min(half_w, d + 0.5) - max(-half_w, d - 0.5), 0.0, 1.0);
}

struct Knots {
    push: f32,     // sideways shift of the grain (tile widths)
    mask: f32,     // 1 inside a knot
    rim: f32,      // dark bark ring around it
    heart: f32,    // grain value inside it
    crack: f32,    // drying crack through its heart
};

fn wg_knots(key: u32, c: f32, a: f32, pos: vec2<f32>, W: f32) -> Knots {
    var o = Knots(0.0, 0.0, 0.0, 0.5, 0.0);
    let n = f32(KNOT_CELLS);
    let kc = floor(c * n);
    let ka = floor(a * n);
    let burr = fr_noise(hash_seed(key, 1u), pos, 48, 7, 0.62, W);            // ragged bark, rough heart
    for (var dj = -1; dj <= 1; dj++) {
        for (var di = -1; di <= 1; di++) {
            let i = kc + f32(di);
            let j = ka + f32(dj);
            let ck = hash2(key, wg_wrap(i, KNOT_CELLS), wg_wrap(j, KNOT_CELLS));
            if (!(wg_u(ck, 0u) < params.knots)) { continue; }
            let dc = (c * n - i - wg_u(ck, 1u)) * (1.0 / n);
            let da = (a * n - j - wg_u(ck, 2u)) * (1.0 / n) / (1.2 + 0.6 * wg_u(ck, 3u));
            let u4 = wg_u(ck, 4u);
            let rk = params.knot_size * (0.5 + 0.7 * u4 * u4);              // texels
            let rr = max(dc * dc + da * da, 1e-12);
            // an outline that is not quite an oval: second and third harmonics of the angle
            let c2 = (dc * dc - da * da) / rr;
            let s2 = 2.0 * dc * da / rr;
            let ln = sqrt(rr);
            let cs = dc / ln;
            let c3 = cs * (4.0 * cs * cs - 3.0);
            let wob = 1.0 + 0.16 * (wg_u(ck, 5u) - 0.5) * c2 + 0.16 * (wg_u(ck, 6u) - 0.5) * s2
                      + 0.14 * (wg_u(ck, 7u) - 0.5) * c3 + 0.34 * burr;
            let rn = ln * W / (rk * wob);                                   // 1 on the knot's edge
            // the grain passes the knot as a stream passes a post
            let fade = clamp(1.0 - rr / (KNOT_REACH * KNOT_REACH), 0.0, 1.0);
            o.push = o.push - dc / max(rn * rn, 1.0) * fade * fade;
            let soft = max(0.1, 0.75 / rk);
            let m = 1.0 - wg_smooth((rn - 1.0 + soft) / (2.0 * soft));
            if (m > o.mask) {
                let pf = frac1(rn * 3.5 + wg_u(ck, 8u));
                let ring = 4.0 * pf * (1.0 - pf);
                let show = clamp(rk / 7.0 - 0.5, 0.0, 1.0);
                o.heart = 0.42 + (0.4 * (ring - 0.6667) + 0.9 * burr) * show - 0.14 * min(rn, 1.0);
                o.mask = m;
            }
            let b = wg_smooth(1.0 - abs(rn - 1.0) / max(0.22, 1.5 / rk));
            o.rim = max(o.rim, b * min(rk / 2.0, 1.0));
            let an = wg_u(ck, 9u) * TAU;
            let q = abs(dc * cos(an) + da * sin(an) + 0.35 * burr * rk / W) * W;
            o.crack = max(o.crack, wg_cover(rk * 0.09 * clamp(1.0 - rn / 0.85, 0.0, 1.0), q));
        }
    }
    return o;
}

// Streaks whose mean over a few cells is 0 (gradient noise across, values wandering along): the finest fibres, which a
// texel averages, then fade out evenly instead of leaving a stain. About -0.5..0.5.
fn wg_fine(key: u32, c: f32, a: f32, nc: i32, na: i32) -> f32 {
    let i = floor(c);
    let t = c - i;
    let g0 = wg_column(key, i, a, nc, na) - 0.5;
    let g1 = wg_column(key, i + 1.0, a, nc, na) - 0.5;
    let f = fade_quintic(t);
    return 3.0 * (g0 * t * (1.0 - f) + g1 * (t - 1.0) * f);
}

// Short dark pores: one per cell with chance 1/2, a thin lens along the grain, often finer than a texel.
fn wg_pores(key: u32, c: f32, a: f32, nc: i32, na: i32, tex: f32) -> f32 {
    let ic = floor(c);
    let ia = floor(a);
    var v = 0.0;
    for (var dj = -1; dj <= 1; dj++) {
        for (var di = -1; di <= 1; di++) {
            let i = ic + f32(di);
            let j = ia + f32(dj);
            let ck = hash2(key, wg_wrap(i, nc), wg_wrap(j, na));
            if (!(wg_u(ck, 0u) < 0.5)) { continue; }
            let dc = abs((c - i) - wg_u(ck, 1u));
            let tl = ((a - j) - wg_u(ck, 2u)) / (0.35 + 0.6 * wg_u(ck, 3u));
            let wd = (0.1 + 0.16 * wg_u(ck, 4u)) * tex;
            let wide = max(wd, 0.3);
            v = max(v, clamp(1.0 - tl * tl, 0.0, 1.0) * clamp(1.0 - dc * tex / wide, 0.0, 1.0) * (wd / wide));
        }
    }
    return v;
}

// Noise that stays on one level and then jumps: a split keeps to its fibre and hops over to the next.
fn wg_steps(key: u32, k: u32, x: f32) -> f32 {
    let i = floor(x);
    let u = u01(hash2(key, k, u32(i32(i) & 255)));
    let v = u01(hash2(key, k, u32((i32(i) + 1) & 255)));
    return u + (v - u) * wg_smooth((x - i - 0.35) / 0.3);
}

// Drying checks: straight thin splits along the grain, stepping from fibre to fibre, tapered to both ends; nc x na of
// them per tile at most, size = their width.
fn wg_checks(key: u32, c: f32, a: f32, W: f32, nc: i32, na: i32, chance: f32, size: f32) -> f32 {
    let cc = c * f32(nc);
    let ca = a * f32(na);
    let ic = floor(cc);
    let ia = floor(ca);
    var v = 0.0;
    for (var dj = -1; dj <= 1; dj++) {
        for (var di = -1; di <= 1; di++) {
            let i = ic + f32(di);
            let j = ia + f32(dj);
            let ck = hash2(key, wg_wrap(i, nc), wg_wrap(j, na));
            if (!(wg_u(ck, 0u) < chance)) { continue; }
            let da = (ca - j) - wg_u(ck, 2u);
            let u3 = wg_u(ck, 3u);
            let tl = da / (0.25 + 0.7 * u3 * u3);
            let x = da + 2.0;
            let sway = 0.10 * (wg_vn1(ck, 5u, x * 2.5, 64) - 0.5) + 0.07 * (wg_steps(ck, 6u, x * 13.0) - 0.5)
                       + 0.03 * (wg_steps(ck, 8u, x * 41.0) - 0.5);
            let dc = abs((cc - i) - wg_u(ck, 1u) - sway) * W / f32(nc);
            let wd = (0.0004 + 0.0014 * wg_u(ck, 4u)) * size * W * clamp(1.0 - tl * tl, 0.0, 1.0)
                     * (0.25 + 0.9 * wg_vn1(ck, 7u, x * 19.0, 128) + 0.6 * wg_vn1(ck, 9u, x * 83.0, 512));
            v = max(v, wg_cover(wd, dc));
        }
    }
    return v;
}

// Broken fibres, -1..1: one per cell with chance share. It ends in a ragged point where it broke, standing up (or torn out), and sinks
// into the wood towards its other end. rag = a noise that frays the outline.
fn wg_strands(key: u32, c: f32, a: f32, nc: i32, na: i32, share: f32, W: f32, rag: f32) -> f32 {
    let ic = floor(c);
    let soft = max(f32(nc) / W, 0.08);
    var out = 0.0;
    for (var di = -1; di <= 1; di++) {
        let i = wg_wrap(ic + f32(di), nc);
        let aa = a + u01(hash3(key, i, 0u, 7u));
        let ja = floor(aa);
        for (var dj = -1; dj <= 1; dj++) {
            let j = ja + f32(dj);
            let h = hash2(key, i, wg_wrap(j, na));
            if (!(wg_u(h, 0u) < share)) { continue; }
            let u1 = wg_u(h, 1u);
            var t = (aa - j - 0.5 * wg_u(h, 2u)) / (0.25 + 0.75 * u1 * u1);
            if (!(wg_u(h, 3u) < 0.5)) { t = 1.0 - t; }
            t = t + 0.10 * rag;
            let s = clamp(t, 0.0, 1.0);
            let wide = (0.2 + 0.4 * wg_u(h, 5u)) * sqrt(clamp(t / 0.16, 0.0, 1.0)) * (1.0 - 0.6 * s);
            let d = abs(c - (ic + f32(di)) - 0.5 - 0.35 * (wg_u(h, 6u) - 0.5) - 0.5 * (wg_u(h, 4u) - 0.5) * s * s - 0.30 * rag);
            let m = clamp((wide - d) / soft + 0.5, 0.0, 1.0) * clamp(wide / soft * 2.0, 0.0, 1.0) * clamp((1.0 - t) / 0.4, 0.0, 1.0);
            let v = m * select(-1.0, 1.0, wg_u(h, 7u) < 0.5) * (0.35 + 0.65 * wg_u(h, 8u)) * (1.0 - 0.5 * s);
            if (t > 0.0 && abs(v) > abs(out)) { out = v; }
        }
    }
    return out;
}

// Broken fibres of all sizes together, about -1..1: added to the fibres.
fn wg_splinters(key: u32, c: f32, a: f32, W: f32) -> f32 {
    let fs = params.fiber_scale;
    let kf = hash_seed(key, 13u);
    let rag = wg_fine(hash_seed(kf, 31u), c * f32(fs * 4), a * f32(fs), fs * 4, fs);
    var across = array<i32, 4>(fs / 2, fs, fs * 2, fs * 4);
    var asp = array<i32, 4>(9, 8, 7, 6);
    var am = array<f32, 4>(0.55, 0.5, 0.45, 0.4);
    var out = 0.0;
    for (var q = 0u; q < 4u; q++) {
        let nc = across[q];
        let na = max(nc / asp[q], 2);
        let wo = clamp(2.0 - f32(nc) / (0.5 * W), 0.0, 1.0);
        if (wo <= 0.0) { break; }
        out = out + am[q] * wo * wg_strands(hash_seed(kf, 32u + q), c * f32(nc), a * f32(na), nc, na, 0.6, W, rag);
    }
    return params.splinters * out;
}

// The grain at one point: fibres, pores and growth rings. push = the shift of the grain line, dens =
// years per board width, across = board widths from the board's middle, inv = board widths per tile, broken = the splinters.
fn wg_grain(key: u32, c: f32, a: f32, push: f32, dens: f32, across: f32, inv: f32, W: f32, broken: f32) -> f32 {
    let warp = params.ring_warp;
    let kf = hash_seed(key, 13u);
    var fib = 0.0;
    var fray = 0.0;                                         // the coarse fibres alone
    var amp = 0.45;
    for (var o = 0u; o < OCTAVES; o++) {
        let nc = params.fiber_scale << o;
        var asp = ASPECT;
        let na = max(nc / asp[o], 2);
        let wo = clamp(2.0 - f32(nc) / (2.0 * W), 0.0, 1.0);
        if (wo <= 0.0) { break; }
        let x = c * f32(nc) + push * f32(nc);
        if (o < 2u) {
            fib = fib + amp * wo * (wg_streaks(hash_seed(kf, o), x, a * f32(na), nc, na) - 0.5);
        } else {
            fib = fib + amp * wo * wg_fine(hash_seed(kf, o), x, a * f32(na), nc, na);
        }
        if (o == 1u) { fray = fib; }
        amp = min(amp + 0.3, 1.05);                                          // the fine ones carry the most contrast
    }
    fib = fib + broken;
    let pn = 2 * params.fiber_scale;
    let pa = max(params.fiber_scale / 5, 2);
    let pore = wg_pores(hash_seed(key, 14u), c * f32(pn) + push * f32(pn), a * f32(pa), pn, pa, W / f32(pn));

    var side = 1.0;
    var ph = 0.0;
    var foot = 0.0;                                         // years per texel
    var years = 0.0;
    if (params.has_uv == 1u) {
        let x = across + push * inv - 1.5 * (u01(hash2(key, 0u, 1u)) - 0.5);
        var q = frac1(a + u01(hash2(key, 1u, 1u)));
        q = select(1.0 - q, q, u01(hash2(key, 2u, 1u)) < 0.5);
        var ramp = 0.0;
        if (q < 0.8) {
            ramp = wg_smooth(q / 0.8);
        } else {
            ramp = 1.0 - wg_smooth((q - 0.8) / 0.2);
        }
        let d = 0.05 + 0.3 * u01(hash2(key, 3u, 1u))
                + warp * ((0.3 + 0.9 * u01(hash2(key, 4u, 1u))) * ramp + 0.2 * wg_vn1(key, 21u, a * 5.0, 5)
                          + 0.1 * wg_vn1(key, 23u, a * 13.0, 13) + 0.05 * wg_vn1(key, 24u, a * 31.0, 31));
        let rad = sqrt(x * x + d * d);
        side = abs(x) / rad;
        ph = rad * dens;
        ph = ph + 0.9 * wg_vn1(key, 22u, ph * 0.35, 1024) + 1.6 * wg_vn1(key, 25u, ph * 0.11, 1024);   // lean and fat years
        foot = dens * inv * side / W;
    } else {
        // one straight-grained sheet: a whole number of years across, bent too gently to turn back
        years = max(floor(dens * 4.0 + 0.5), 1.0);
        let bend = wg_streaks(hash_seed(key, 17u), c * 3.0, a * 2.0, 3, 2);
        ph = c * years + push * years + 0.12 * warp * years * bend;
        foot = years / W;
    }
    ph = ph + 0.6 * params.fiber_strength * fray + 2.0;                       // rings feather out along the fibres
    var yr = floor(ph);
    let t = ph - yr;
    let fall = clamp(0.5 * foot, 0.1, 0.6);
    if (params.has_uv == 0u) { yr = f32(wrap_coord(i32(yr), i32(years))); }
    let year = 0.3 + 0.7 * u01(hash2(hash_seed(key, 15u), bitcast<u32>(i32(yr)), 0u));
    var late = wg_smooth((t - 0.25) / 0.7) * (1.0 - wg_smooth((t - 1.0 + fall) / fall)) * year;
    let show = clamp(2.0 - foot, 0.0, 1.0) * (0.5 + 0.5 * wg_smooth(side * 1.2));
    late = LATE_MEAN + (late - LATE_MEAN) * show;

    let y = 3.0 * params.ring_strength * (late - LATE_MEAN)
            + params.fiber_strength * (2.2 * fib - 3.0 * (pore * (0.25 + 1.25 * (1.0 - wg_smooth((t - 0.2) / 0.4))) - 0.06));   // pores: mostly in the early wood
    return 0.5 + 0.5 * y / sqrt(1.0 + y * y);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n2 = vec2<i32>(ctx.size);
    let W = f32(ctx.size.x);
    let pos = texel_uv(gid.xy, ctx.size);
    let s = hash_seed(ctx.seed, params.seed);
    var board = 0u;
    if (params.has_id == 1u) { board = textureLoad(id, p, 0).r; }
    let key = hash_seed(s, board);

    // which way the grain runs, and how wide the board is: from how fast its uv changes. The smaller
    // of the two one-sided steps: the other one may cross into the next board.
    var up = params.direction == 2u;
    var inv = 1.0;                              // board widths per tile width
    var buv = vec2<f32>(0.0);
    if (params.has_uv == 1u) {
        buv = textureLoad(uv, p, 0).xy;
        let g0 = abs(load_wrapped(uv, p + vec2<i32>(1, 0), n2).x - buv.x);
        let g1 = abs(buv.x - load_wrapped(uv, p - vec2<i32>(1, 0), n2).x);
        let g2 = abs(load_wrapped(uv, p + vec2<i32>(0, 1), n2).y - buv.y);
        let g3 = abs(buv.y - load_wrapped(uv, p - vec2<i32>(0, 1), n2).y);
        let gx = min(g0, g1);
        let gy = min(g2, g3);
        if (params.direction == 0u) { up = gy < 0.98 * gx; }
        inv = clamp(select(gy, gx, up) * W, 1.0, W);
    }
    let c = select(pos.y, pos.x, up);
    let a = select(pos.x, pos.y, up);
    let across = select(buv.y, buv.x, up) - 0.5;
    let dens = params.ring_scale * (0.75 + 0.6 * u01(hash2(key, 5u, 1u)));      // years per board width

    let kn = wg_knots(hash_seed(key, 11u), c, a, pos, W);
    // the grain line this texel lies on, as a shift across (tile widths)
    let push = kn.push + 0.024 * params.ring_warp * (wg_streaks(hash_seed(key, 12u), c * 6.0, a * 3.0, 6, 3) - 0.5
                                                       + 0.3 * (wg_streaks(hash_seed(key, 18u), c * 17.0, a * 9.0, 17, 9) - 0.5)
                                                       + 0.12 * (wg_streaks(hash_seed(key, 26u), c * 53.0, a * 41.0, 53, 41) - 0.5));

    // Fibres, pores and rings are fine across the grain and slow along it: TAPS samples across the
    // texel, averaged at the end, keep them from aliasing.
    var broken = 0.0;
    if (params.splinters > 0.0) { broken = wg_splinters(key, c + push, a, W); }
    var g = 0.0;
    for (var tap = 0; tap < TAPS; tap++) {
        let dt = ((f32(tap) + 0.5) / f32(TAPS) - 0.5) / W;
        g = g + wg_grain(key, c + dt, a, push, dens, across + dt * inv, inv, W, broken) / f32(TAPS);
    }

    let big = wg_checks(hash_seed(key, 16u), c + push, a, W, 24, 4, 0.55 * params.checks, 1.0);
    let hair = wg_checks(hash_seed(key, 19u), c + push, a, W, 89, 13, 0.4 * params.checks, 0.45);
    let chk = max(max(big, hair) * (1.0 - kn.mask), kn.crack);

    g = (g + (kn.heart - g) * kn.mask) * (1.0 - 0.7 * kn.rim);
    textureStore(out_grain, p, gray4(g * (1.0 - 0.85 * chk)));
    textureStore(out_height, p, gray4((0.45 + 0.5 * g + 0.05 * kn.mask) * (1.0 - chk)));
    textureStore(out_checks, p, gray4(chk));
    textureStore(out_knots, p, gray4(kn.mask));
}
