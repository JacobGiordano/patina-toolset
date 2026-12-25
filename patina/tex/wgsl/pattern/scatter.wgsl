// scatter: stamp kernel of the scatter node.
// Mirror: patina/tex/reference/scatter.py (bucket grid and stamp maths there).
// table: rows [0, G*G) = (start, count, 0, 0) per cell; then two rows per entry:
// (x, y, cos, sin) in texels, (half_len, half_wid, value, stamp index).
// params.shape: 0 disc, 1 square, 2 line, 3 star, 4 leaf, 5 pebble, 6 chip, 7 footprint, 8 tuft;
// profile: 0 flat, 1 dome, 2 cone; combine: 0 max, 1 add.
// The organic shapes 4-8 vary per stamp (hash2(seed_hash, idx, 10..)). The uv output: the winning stamp's local coordinates q / half_len (x along the stamp,
// y across it, rotated with it), (0, 0) where no stamp.
// Optional inputs, each behind its has_ flag:
// - density: candidate i is kept when u01(hash2(seed_hash, i, 7)) < density at its exact
//   centre (bilinear, wrapped). A rejected candidate adds nothing and never wins the id.
// - value_from: the stamp's value times value_from at its centre (same read).
// - stamp: the stamp image (box-reduced to S x S by scatter_reduce first, or the input
//   itself when S is the render size), drawn instead of the built-in shape: local
//   coordinates q (texels) -> uv = q / (2 half_len) + 0.5, 0 outside [0, 1]. With
//   stamp_grid g the image is g x g cells; stamp i takes cell hash2(seed_hash, i, 8) % g^2,
//   inset by half a reduced texel; bilinear with clamped addressing (never wrapped).
// The node's version 3 adds params.natural (0 = the exact shapes below; else the strength): every stamp bent, broken and grained in
// its own way (natural_stamp). uv then follows the bent stamp.
// #include "lib/pattern.wgsl"
// #include "lib/fractal.wgsl"

const STAR_INNER: f32 = 0.38;
const TAU: f32 = 6.2831853;
const CHIP_N: u32 = 7u;

// Leaf: an almond (vesica) pointed at both ends along x, wider towards the stem end (-x),
// plus a short stem. hw = half width.
fn sd_leaf(p: vec2<f32>, hl: f32, hw: f32) -> f32 {
    let w = max(hw, 0.5);
    let k = clamp(1.0 - 0.3 * p.x / hl, 0.6, 1.4);
    let qx = abs(p.y) / k;
    let qy = abs(p.x);
    let r = (hl * hl + w * w) / (2.0 * w);
    let dd = r - w;
    let b = hl;
    var d = 0.0;
    if ((qy - b) * dd > qx * b) {
        d = sqrt(qx * qx + (qy - b) * (qy - b));
    } else {
        d = sqrt((qx + dd) * (qx + dd) + qy * qy) - r;
    }
    d = d * min(k, 1.0);
    // stem: a segment from (-hl, 0) to (-1.3 hl, 0)
    let sx = clamp(p.x, -1.3 * hl, -hl);
    let sw = max(0.035 * hl, 0.5);
    let ds = sqrt((p.x - sx) * (p.x - sx) + p.y * p.y) - sw;
    return min(d, ds);
}

// Pebble: a squashed, lumpy disc; low harmonics with random phases per stamp.
fn sd_pebble(p: vec2<f32>, hl: f32, idx: u32) -> f32 {
    let sh = params.seed_hash;
    let e = 1.0 + 0.45 * u01(hash2(sh, idx, 10u));
    let q = vec2<f32>(p.x, p.y * e);
    let r = sqrt(q.x * q.x + q.y * q.y);
    let a = atan2(q.y, q.x);
    let f = 1.0 + 0.09 * cos(2.0 * a + TAU * u01(hash2(sh, idx, 11u)))
                + 0.06 * cos(3.0 * a + TAU * u01(hash2(sh, idx, 12u)))
                + 0.03 * cos(5.0 * a + TAU * u01(hash2(sh, idx, 13u)));
    return (r - hl * f) * 0.85;
}

// Chip: a random 7-sided star-shaped polygon (sharp corners, straight sides); exact
// signed distance (iq's sdPolygon, MIT).
fn chip_vertex(k: u32, hl: f32, idx: u32) -> vec2<f32> {
    let sh = params.seed_hash;
    let a = TAU * (f32(k) + 0.7 * (u01(hash3(sh, idx, k, 14u)) - 0.5)) / f32(CHIP_N);
    let r = hl * (0.5 + 0.5 * u01(hash3(sh, idx, k, 15u)));
    return vec2<f32>(r * cos(a), r * 0.75 * sin(a));
}

fn sd_chip(p: vec2<f32>, hl: f32, idx: u32) -> f32 {
    var vj = chip_vertex(CHIP_N - 1u, hl, idx);
    let v0 = chip_vertex(0u, hl, idx);
    var d = dot(p - v0, p - v0);
    var s = 1.0;
    for (var i = 0u; i < CHIP_N; i = i + 1u) {
        let vi = chip_vertex(i, hl, idx);
        let e = vj - vi;
        let w = p - vi;
        let b = w - e * clamp(dot(w, e) / max(dot(e, e), 1e-12), 0.0, 1.0);
        d = min(d, dot(b, b));
        let c1 = p.y >= vi.y;
        let c2 = p.y < vj.y;
        let c3 = e.x * w.y > e.y * w.x;
        if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) {
            s = -s;
        }
        vj = vi;
    }
    return s * sqrt(d);
}

fn sd_ellipse_approx(p: vec2<f32>, r: vec2<f32>) -> f32 {
    let q = p / r;
    return (sqrt(q.x * q.x + q.y * q.y) - 1.0) * min(r.x, r.y);
}

// Footprint: a shoe sole along x (toe at +x): forefoot and heel ellipses, smooth union.
fn sd_footprint(p: vec2<f32>, hl: f32) -> f32 {
    let a = sd_ellipse_approx(p - vec2<f32>(0.35 * hl, 0.06 * hl), vec2<f32>(0.65 * hl, 0.37 * hl));
    let b = sd_ellipse_approx(p - vec2<f32>(-0.65 * hl, 0.0), vec2<f32>(0.35 * hl, 0.29 * hl));
    let k = 0.45 * hl;
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return b + (a - b) * h - k * h * (1.0 - h);
}

// Tuft: a grass tuft seen from above, 7 to 13 thin blades from the centre, each a slightly curved
// parabola t = c s^2 in its own frame, tapering from hw to 15 % at the tip, longer towards +x.
const TUFT_BEND: f32 = 0.8;

fn sd_tuft(p: vec2<f32>, hl: f32, hw: f32, idx: u32) -> f32 {
    let sh = params.seed_hash;
    let nb = hash2(sh, idx, 16u) % 7u + 7u;
    let w0 = max(hw, 0.5);
    let a0 = TAU * u01(hash2(sh, idx, 17u));
    var d = 1e9;
    for (var k = 0u; k < nb; k = k + 1u) {
        let a = a0 + TAU * (f32(k) + 0.8 * (u01(hash3(sh, idx, k, 18u)) - 0.5)) / f32(nb);
        let ca = cos(a);
        let sa = sin(a);
        let L = (hl * (0.8 + 0.2 * ca)) * (0.45 + 0.55 * u01(hash3(sh, idx, k, 19u)));
        let c = ((u01(hash3(sh, idx, k, 20u)) - 0.5) * TUFT_BEND) / L;
        let s = ca * p.x + sa * p.y;
        let t = ca * p.y - sa * p.x;
        let sc = clamp(s, 0.0, L);
        let off = t - c * sc * sc;
        let slope = 2.0 * c * sc;
        let ds = s - sc;
        let dist = sqrt(ds * ds + off * off / (1.0 + slope * slope));
        let wid = w0 * (1.0 - 0.85 * sc / L);
        d = min(d, dist - wid);
    }
    return d;
}

fn stamp_value(p: vec2<f32>, hl: f32, hw: f32, v: f32, idx: u32) -> f32 {
    var d = 0.0;
    var rin = hl;
    if (params.shape == 0u) {
        d = sqrt(p.x * p.x + p.y * p.y) - hl;
    } else if (params.shape == 1u) {
        d = sd_box(p, vec2<f32>(hl, hl));
    } else if (params.shape == 2u) {
        let qx = abs(p.x) - max(hl - hw, 0.0);
        let ox = max(qx, 0.0);
        d = sqrt(ox * ox + p.y * p.y) - hw;
        rin = hw;
    } else if (params.shape == 3u) {
        d = sd_star(p, hl, 5, 3.0);
        rin = hl * STAR_INNER;
    } else if (params.shape == 4u) {
        d = sd_leaf(p, hl, hw);
        rin = max(hw, 0.5);
    } else if (params.shape == 5u) {
        d = sd_pebble(p, hl, idx);
        rin = hl * 0.6;
    } else if (params.shape == 6u) {
        d = sd_chip(p, hl, idx);
        rin = hl * 0.35;
    } else if (params.shape == 8u) {
        d = sd_tuft(p, hl, hw, idx);
        rin = max(hw, 0.5);
    } else {
        d = sd_footprint(p, hl);
        rin = hl * 0.27;
    }
    let fw = max(params.softness * rin, 1.0);
    var e = clamp(0.5 - d / fw, 0.0, 1.0);
    let inner = clamp(-d / rin, 0.0, 1.0);
    if (params.profile == 1u) {
        e = e * sqrt(clamp(inner * (2.0 - inner), 0.0, 1.0));
    } else if (params.profile == 2u) {
        e = e * inner;
    }
    if (params.shape == 2u) {
        let t = p.x / hl;
        e = e * clamp(1.0 - t * t, 0.0, 1.0);
    }
    return v * e;
}

// ---- natural stamps (params.natural > 0). q = local offset in half lengths, hl = half length in texels, asp = half width in
// half lengths, k = params.natural (1 = as found in nature). Described in patina/tex/reference/scatter.py.

struct Stamp { d: f32, z: f32, uv: vec2<f32> }     // d: signed distance (half lengths, < 0 inside); z: height 0..1 for dome and cone

fn st_u(idx: u32, c: u32) -> f32 {
    return u01(hash3(params.seed_hash, idx, c, 30u));
}

// Fractal noise in the stamp's own frame: f cells per half length, fading out at the texel.
fn st_noise(key: u32, q: vec2<f32>, f: i32, octaves: i32, gain: f32, hl: f32) -> f32 {
    return fr_noise(key, q * 0.0625 + 0.5, f * 16, octaves, gain, 16.0 * hl);
}

fn st_smin(a: f32, b: f32, m: f32) -> f32 {
    let h = max(m - abs(a - b), 0.0) / m;
    return min(a, b) - h * h * m * 0.25;
}

// Broken stone: 5 to 8 sides, some slanting, some steep, three faces on top; faces a little hollow or full, edges sharp in
// one place and worn in the next.
fn st_stone(q: vec2<f32>, g0: vec2<f32>, key: u32, idx: u32, k: f32, hl: f32) -> Stamp {
    let n = 5u + hash3(params.seed_hash, idx, 0u, 31u) % 4u;
    let el = 1.0 + 0.45 * st_u(idx, 1u);
    let g = vec2<f32>(g0.x, g0.y * el);
    let melt = 0.02 + 0.10 * k * fr_smooth(-0.05, 0.25, st_noise(hash_seed(key, 7u), q, 2, 3, 0.5, hl));
    var e = 1.25 - length(g);          // sides that nearly run parallel would make a needle: its point breaks off
    var z = 3.0 * e;
    for (var j = 0u; j < n; j++) {
        let a = TAU * (f32(j) + 0.8 * (st_u(idx, 10u + j) - 0.5)) / f32(n);
        let c = cos(a);
        let s = sin(a);
        let t = g.y * c - g.x * s;
        let r = 0.47 + 0.31 * st_u(idx, 20u + j) - g.x * c - g.y * s - k * (0.16 * st_u(idx, 30u + j) - 0.05) * t * t;
        let u = st_u(idx, 40u + j);
        let steep = select(1.7 + 4.4 * u, 1.0 + 2.6 * u, u < 0.4) * select(1.35, 1.15, params.profile == 2u);
        e = min(e, r);
        z = st_smin(z, steep * r, melt);
    }
    let slant = select(0.55, 1.1, params.profile == 2u);          // cone: a pointed splinter
    for (var j = 0u; j < 3u; j++) {
        let a = TAU * st_u(idx, 50u + j);
        let u = st_u(idx, 55u + j);
        let m = 0.10 + slant * u * u;
        let top = 1.02 + 0.25 * m - m * (g.x * cos(a) + g.y * sin(a)) - k * (0.22 * st_u(idx, 60u + j) - 0.06) * dot(g, g);
        z = st_smin(z, top, melt);
    }
    return Stamp(-e / el, z + 0.12 * k * st_noise(hash_seed(key, 5u), q, 1, 10, 0.6, hl), q);
}

// Leaf: midrib along a bend, halves of unequal width, a crooked margin; the blade curls, puffs up between its side veins.
fn st_leaf(q: vec2<f32>, asp: f32, key: u32, idx: u32, k: f32, hl: f32) -> Stamp {
    let bow = 0.45 * k * (st_u(idx, 1u) - 0.5);
    let x = q.x;
    let y = q.y - bow * (x * x - 0.3);
    let side = select(0u, 1u, y < 0.0);
    let t = clamp(0.5 * (x + 1.0), 0.0, 1.0);
    let lobe = pow(t, 0.62 + 0.15 * st_u(idx, 2u)) * pow(1.0 - t, 0.80 + 0.25 * st_u(idx, 3u)) * 2.55;
    let edge = st_noise(hash_seed(key, 1u + side), vec2<f32>(x, 0.37), 3, 6, 0.5, hl);
    let w = max(asp * lobe * (1.0 + k * (0.24 * (st_u(idx, 4u + side) - 0.5) + 0.42 * edge)), 1e-4);
    let ay = abs(y);
    var d = max((ay - w) * 0.8, abs(x) - 1.0);
    let sx = clamp(x, -1.38, -0.96);                               // the stem bends on
    let sw = max(0.012 + 0.018 * (-0.96 - sx), 0.6 / hl);          // its soft edge is never wider than the stem
    let stem = (length(vec2<f32>(x - sx, y + 0.5 * k * (st_u(idx, 6u) - 0.5) * min(x + 1.0, 0.0) * 0.6)) - sw) * max(params.softness * asp / (2.0 * sw), 1.0);
    let ny = clamp(ay / w, 0.0, 1.0);
    let v = (x - 0.55 * ay / max(asp, 0.05) * 0.5) * 5.5 + 0.35 * f32(side) + 0.5 * k * st_noise(hash_seed(key, 3u), q, 2, 2, 0.5, hl);
    let fv = v - floor(v);
    let puff = sqrt(max(4.0 * fv * (1.0 - fv), 0.0)) * ny * (1.0 - 0.6 * ny);
    let rib = max(1.0 - ay / (0.035 * (1.3 - t)), 0.0);
    let curl = k * 0.32 * (st_u(idx, 7u) - 0.45);
    let cone = params.profile == 2u;
    let lift = 0.36 * min(k, 1.0) * (st_u(idx, 9u) - 0.5);          // of two leaves that cross, one lies on top
    var z = lift + select(0.76 - 0.10 * ny, 0.88 - 0.74 * ny, cone) + curl * ny * ny + 0.14 * k * (st_u(idx, 8u) - 0.5) * x + 0.16 * puff - 0.10 * rib
        + k * (0.16 * st_noise(hash_seed(key, 4u), q, 2, 2, 0.5, hl) + 0.05 * st_noise(hash_seed(key, 5u), q, 9, 6, 0.65, hl));
    if (stem < d) { z = 0.66 + lift; }
    return Stamp(min(d, stem), z, vec2<f32>(x, y));
}

// Tuft: 14 to 25 blades, each with its own length, width, bend and height, lying over one another.
fn st_tuft(q: vec2<f32>, asp: f32, idx: u32, k: f32, hl: f32) -> Stamp {
    let sh = params.seed_hash;
    let nb = 14u + hash2(sh, idx, 16u) % 12u;
    let a0 = TAU * u01(hash2(sh, idx, 17u));
    var d = 9.0;
    var z = 0.0;
    for (var j = 0u; j < nb; j++) {
        let a = a0 + TAU * (f32(j) + 2.2 * (u01(hash3(sh, idx, j, 18u)) - 0.5)) / f32(nb);
        let ca = cos(a);
        let sa = sin(a);
        let L = (0.8 + 0.2 * ca) * (0.30 + 0.70 * u01(hash3(sh, idx, j, 19u)));
        let c = (u01(hash3(sh, idx, j, 20u)) - 0.5) * (0.7 + 0.5 * k) / L;
        let c3 = (u01(hash3(sh, idx, j, 21u)) - 0.5) * 0.7 * k / (L * L);
        let g = q - 0.22 * k * (vec2<f32>(u01(hash3(sh, idx, j, 24u)), u01(hash3(sh, idx, j, 25u))) - 0.5);
        let s = ca * g.x + sa * g.y;
        let sc = clamp(s, 0.0, L);
        let off = ca * g.y - sa * g.x - (c + c3 * sc) * sc * sc;
        let slope = (2.0 * c + 3.0 * c3 * sc) * sc;
        let ds = s - sc;
        let r = sqrt(ds * ds + off * off / (1.0 + slope * slope));
        let u = u01(hash3(sh, idx, j, 22u));
        let rel = sc / L;
        let w = max(asp, 0.5 / hl) * (0.55 + 0.6 * u) * (1.0 - 0.88 * rel * rel) * (0.65 + 0.35 * min(rel * 4.0, 1.0));
        d = min(d, r - w);
        let inside = clamp(0.5 + (w - r) * hl, 0.0, 1.0);
        let body = 1.0 - select(0.35, 1.0, params.profile == 2u) * min(r / w, 1.0);
        z = max(z, inside * body * (0.55 + 0.45 * u01(hash3(sh, idx, j, 23u))) * (1.0 - 0.5 * rel));
    }
    return Stamp(d, z, q);
}

fn natural_stamp(q: vec2<f32>, asp: f32, hl: f32, idx: u32) -> Stamp {
    let k = params.natural;
    let key = hash_seed(params.seed_hash, idx + 77u);
    if (params.shape == 4u) { return st_leaf(q, asp, key, idx, k, hl); }
    if (params.shape == 8u) { return st_tuft(q, asp, idx, k, hl); }
    if (params.shape == 2u) {                                      // line: a bent stroke of uneven width, streaked along its length
        let bow = k * (0.16 * (st_u(idx, 1u) - 0.5) * (1.0 - q.x * q.x) + 0.10 * st_noise(hash_seed(key, 1u), vec2<f32>(q.x, 0.37), 1, 3, 0.45, hl));
        let y = q.y - bow;
        let w = max(asp, 0.5 / hl) * max(1.0 + k * (0.9 * st_noise(hash_seed(key, 2u), vec2<f32>(q.x, 0.37), 3, 6, 0.6, hl)), 0.2);
        let r = length(vec2<f32>(max(abs(q.x) - max(1.0 - w, 0.0), 0.0), y));
        let inner = clamp(1.0 - r / w, 0.0, 1.0);
        let streak = st_noise(hash_seed(key, 3u), vec2<f32>(q.x, y * 12.0), 2, 4, 0.6, hl / 12.0);
        var z = inner;
        if (params.profile == 1u) { z = sqrt(inner * (2.0 - inner)); }
        return Stamp(r - w, z * (0.92 + 0.5 * k * streak), vec2<f32>(q.x, y));
    }
    let bend = vec2<f32>(st_noise(hash_seed(key, 1u), q, 1, 2, 0.5, hl), st_noise(hash_seed(key, 2u), q, 1, 2, 0.5, hl));
    let fray = vec2<f32>(st_noise(hash_seed(key, 3u), q, 4, 6, 0.6, hl), st_noise(hash_seed(key, 4u), q, 4, 6, 0.6, hl));
    if (params.shape == 6u) { return st_stone(q, q + k * (0.18 * bend + 0.07 * fray), key, idx, k, hl); }
    let grain = st_noise(hash_seed(key, 5u), q, 2, 9, 0.6, hl);
    let swell = st_noise(hash_seed(key, 6u), q, 1, 2, 0.5, hl);
    if (params.shape == 0u || params.shape == 5u) {                // disc: a blot or pit; pebble: worn round, longer than wide
        let round = params.shape == 5u;
        let g = q + k * (select(0.30, 0.20, round) * bend + select(0.045 + 0.05 * st_u(idx, 5u), 0.02, round) * fray);
        let el = 1.0 + select(0.15, 0.6, round) * st_u(idx, 1u);
        let r = length(vec2<f32>(g.x, g.y * el)) / ((select(1.02, 0.86, round) + select(0.0, 0.2, round) * st_u(idx, 6u)) * pow(el, 0.4));   // stretched, not shrunk
        var z = 1.0 - min(r, 1.0);
        if (params.profile == 1u) { z = sqrt(max(1.0 - pow(min(r, 1.0), 2.0 + 1.6 * st_u(idx, 2u)), 0.0)); }
        let a = TAU * st_u(idx, 3u);
        let lean = 0.24 * st_u(idx, 4u) * (q.x * cos(a) + q.y * sin(a));
        return Stamp((r - 1.0) / el, z * (0.97 + k * (select(0.24, 0.16, round) * swell - 0.5 * lean + select(0.12, 0.06, round) * grain)), q);
    }
    let g = q + k * (0.12 * bend + 0.07 * fray);
    var d = 0.0;
    var rin = 1.0;
    var shade = 0.92;
    if (params.shape == 1u) {                                      // square: a slab with some corners broken off
        d = sd_box(g, vec2<f32>(1.0, 1.0));
        let c = u32(select(0, 1, g.x > 0.0) + select(0, 2, g.y > 0.0));
        let u = st_u(idx, 10u + c);
        let m = 0.35 + 0.3 * st_u(idx, 20u + c);
        d = max(d, (m * abs(g.x) + (1.0 - m) * abs(g.y) - 1.0 + 0.30 * k * u * u * u) * 1.35);
    } else if (params.shape == 3u) {
        d = sd_star(g, 1.0, 5, 3.0);
        rin = STAR_INNER;
    } else {                                                       // footprint: weight on the ball of the foot and the heel
        d = sd_footprint(g, 1.0);
        rin = 0.27;
        let ball = vec2<f32>((q.x - 0.38) / 0.42, (q.y - 0.05) / 0.34);
        let heel = vec2<f32>((q.x + 0.68) / 0.30, q.y / 0.30);
        shade = 0.74 + 0.24 * max(exp(-dot(ball, ball)), exp(-dot(heel, heel)));
    }
    let inner = clamp(-d / rin, 0.0, 1.0);
    var z = inner;
    if (params.profile == 1u) { z = sqrt(inner * (2.0 - inner)); }
    return Stamp(d, z * (shade + k * (0.22 * swell + 0.12 * grain)), q);
}

fn natural_value(p: vec2<f32>, hl: f32, hw: f32, v: f32, idx: u32) -> vec3<f32> {
    let s = natural_stamp(p / hl, hw / hl, hl, idx);
    var rin = hl;
    if (params.shape == 2u || params.shape == 4u || params.shape == 8u) { rin = max(hw, 0.5); }
    if (params.shape == 3u) { rin = hl * STAR_INNER; }
    if (params.shape == 5u) { rin = hl * 0.6; }
    if (params.shape == 6u) { rin = hl * 0.35; }
    if (params.shape == 7u) { rin = hl * 0.27; }
    let fw = max(params.softness * rin, 1.0);
    var e = clamp(0.5 - s.d * hl / fw, 0.0, 1.0);
    if (params.profile != 0u) { e = e * max(select(s.z, 1.0 - 0.2 * exp((0.8 - s.z) * 5.0), s.z > 0.8), 0.0); }   // no flat tops
    if (params.shape == 2u) { e = e * clamp(1.0 - s.uv.x * s.uv.x, 0.0, 1.0); }
    return vec3<f32>(v * e, s.uv);
}

// Bilinear, wrapped, at continuous texel position c (texel centres at +0.5), a + (b - a) * w.
fn centre_read(t: texture_2d<f32>, c: vec2<f32>) -> f32 {
    let n = vec2<i32>(textureDimensions(t));
    let q = c - 0.5;
    let f = floor(q);
    let w = q - f;
    let p = vec2<i32>(f);
    // density / value_from are render-size fields, a power of two: the mask wrap
    let a = textureLoad(t, wrap_coord2_p2(p, n), 0).r;
    let b = textureLoad(t, wrap_coord2_p2(p + vec2<i32>(1, 0), n), 0).r;
    let e = textureLoad(t, wrap_coord2_p2(p + vec2<i32>(0, 1), n), 0).r;
    let g = textureLoad(t, wrap_coord2_p2(p + vec2<i32>(1, 1), n), 0).r;
    let top = a + (b - a) * w.x;
    let bot = e + (g - e) * w.x;
    return top + (bot - top) * w.y;
}

fn stamp_image(q: vec2<f32>, hl: f32, idx: u32) -> f32 {
    let uv = q / (2.0 * hl) + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return 0.0;
    }
    let n = vec2<i32>(textureDimensions(stamp));
    let g = u32(params.stamp_grid);
    let cs = f32(n.x) / f32(g);
    var cell = 0u;
    if (g > 1u) {
        cell = hash2(params.seed_hash, idx, 8u) % (g * g);
    }
    let o = vec2<f32>(f32(cell % g) * cs, f32(cell / g) * cs);
    let c = o + uv * (cs - 1.0);
    let f = floor(c);
    let w = c - f;
    let p = vec2<i32>(f);
    let a = load_clamped(stamp, p, n).r;
    let b = load_clamped(stamp, p + vec2<i32>(1, 0), n).r;
    let e = load_clamped(stamp, p + vec2<i32>(0, 1), n).r;
    let h = load_clamped(stamp, p + vec2<i32>(1, 1), n).r;
    let top = a + (b - a) * w.x;
    let bot = e + (h - e) * w.x;
    return top + (bot - top) * w.y;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let W = f32(n.x);
    let H = f32(n.y);
    let G = params.grid;
    let cxi = ((2 * i32(gid.x) + 1) * G) / (2 * n.x);
    let cyi = ((2 * i32(gid.y) + 1) * G) / (2 * n.y);
    let cell = table[cyi * G + cxi];
    let start = u32(cell.x);
    let cnt = u32(cell.y);
    let base = u32(G * G);
    let px = f32(gid.x) + 0.5;
    let py = f32(gid.y) + 0.5;
    var acc = 0.0;
    var best = 0.0;
    var id = 0u;
    var buv = vec2<f32>(0.0, 0.0);
    for (var e = 0u; e < cnt; e = e + 1u) {
        let r = base + 2u * (start + e);
        let a = table[r];
        let b = table[r + 1u];
        let idx = u32(b.w);
        var v = b.z;
        var dx = px - a.x;
        var dy = py - a.y;
        let turns = vec2<f32>(floor(dx / W + 0.5), floor(dy / H + 0.5));
        let home = stamp_home(a.xy, turns, vec2<f32>(W, H));
        if (params.has_density == 1u) {
            if (!(u01(hash2(params.seed_hash, idx, 7u)) < centre_read(density, home))) {
                continue;
            }
        }
        if (params.has_value_from == 1u) {
            v = v * centre_read(value_from, home);
        }
        dx = dx - W * turns.x;
        dy = dy - H * turns.y;
        let q = vec2<f32>(a.z * dx + a.w * dy, -a.w * dx + a.z * dy);
        var val = 0.0;
        var suv = q / b.x;
        if (params.natural > 0.0) {
            if (dot(q, q) > params.reach * params.reach * b.x * b.x) { continue; }
            let r = natural_value(q, b.x, b.y, v, idx);
            val = r.x;
            suv = r.yz;
        } else if (params.has_stamp == 1u) {
            val = v * stamp_image(q, b.x, idx);
        } else {
            val = stamp_value(q, b.x, b.y, v, idx);
        }
        if (params.combine == 1u) {
            acc = acc + val;
        }
        if (val > best) {
            best = val;
            id = idx + 1u;
            buv = suv;
        }
    }
    var outv = best;
    if (params.combine == 1u) {
        outv = acc;
    }
    let p = vec2<i32>(gid.xy);
    textureStore(out_height, p, gray4(outv));
    textureStore(out_id, p, vec4<u32>(id, 0u, 0u, 0u));
    textureStore(out_uv, p, vec4<f32>(buv, 0.0, 0.0));
}
