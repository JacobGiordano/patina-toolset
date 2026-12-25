// stack_height: one layer's height mode.
// below = H, the height under the layer; mask (optional, default 1) is clamped to [0, 1];
// profile (optional, default 1) is the layer surface's height p. Outputs the new height H',
// the coverage alpha and the effective mask m = clamp(mask) * opacity. guide (optional; follow > 0):
// the softened height below, which level then counts from.
// Mirror: stack_height() in patina/tex/reference/stack.py.

fn st_smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Tie band of the hard step: 4 ulp (4 * 2^-23) of the largest operand magnitude (at least 1).
const ST_TIE_ULPS: f32 = 4.76837158e-7;

// smoothstep(-s, s, x); with s = 0 a hard step that is 0.5 inside the tie band |x| <= tie and
// 0 / 1 outside it. mag is the largest magnitude that went into x (internals 10.2): a driver that
// fuses level + scale * p into one FMA moves x by an ulp or two, which must not flip an exact tie.
fn st_soft(s: f32, x: f32, mag: f32) -> f32 {
    if (s <= 0.0) {
        let tie = ST_TIE_ULPS * max(mag, 1.0);
        if (x > tie) { return 1.0; }
        if (x < -tie) { return 0.0; }
        return 0.5;
    }
    return st_smooth(-s, s, x);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let h = textureLoad(below, p, 0).r;
    var m0 = 1.0;
    if (params.has_mask == 1u) { m0 = clamp(textureLoad(mask, p, 0).r, 0.0, 1.0); }
    var pr = 1.0;
    if (params.has_profile == 1u) { pr = textureLoad(profile, p, 0).r; }
    let m = m0 * params.opacity;
    let sp = params.scale * pr;
    var hc = params.level + sp;
    // magnitude for the tie band: products and abs only, so no FMA can change it
    var mag = max(max(abs(h), abs(params.level)), abs(sp));
    if (params.has_guide == 1u) {
        let g = textureLoad(guide, p, 0).r;
        hc = hc + g;
        mag = max(mag, abs(g));
    }
    var a = m;
    var hn = h;
    switch params.mode {
        case 0u: { hn = h + m * params.amount * pr; }           // add
        case 1u: { hn = h - m * params.amount * pr; }           // subtract
        case 2u: {                                              // height_max
            if (params.fillet > 0.0) {      // a smooth maximum: it banks up at the contact, and shows as far as it is thick
                let k = params.fillet;
                let q = max(k - abs(hc - h), 0.0) / k;
                let thick = max(hc - h, 0.0) + q * q * k * 0.25;
                a = m * st_smooth(0.0, select(k * 0.125, params.softness, params.softness > 0.0), thick);
                hn = h + m * thick;
            } else {
                a = m * st_soft(params.softness, hc - h, mag);
                hn = h + a * (hc - h);
            }
        }
        case 3u: {                                              // height_min
            a = m * st_soft(params.softness, h - hc, mag);
            hn = h + a * (hc - h);
        }
        case 4u: {                                              // height_blend
            var b = st_soft(params.softness, (hc - h) + (2.0 * m0 - 1.0) * params.range,
                            max(mag, params.range));
            b = b * st_smooth(0.0, 0.02, m0);
            b = 1.0 - (1.0 - b) * st_smooth(0.0, 0.02, 1.0 - m0);
            a = params.opacity * b;
            hn = h + a * (hc - h);
        }
        case 5u: { hn = h + m * (hc - h); }                     // replace
        default: { }                                            // keep
    }
    textureStore(out_height, p, gray4(hn));
    textureStore(out_alpha, p, gray4(a));
    textureStore(out_mask, p, gray4(m));
}
