// scratches (version 3): bundles of thin hairlines with per-hairline width, depth, bend,
// one-sided taper and breakup, dug by hand (rough) or ruled (rough 0). Mirror: patina/tex/reference/scratches.py (host side draws
// the hairlines and the bucket table; layout there).
// Per hairline, local frame x along, y across (texels), t = x / hl, u = (t + 1) / 2:
//   y' = y - bend * (1 - t^2)
//   env = mix(1 - t^2, 1 - u^2, taper)           (0 outside -1 <= t <= 1)
//   e = clamp(1 - |y'| / (hw * sqrt(env)), 0, 1)  (V groove that thins as it fades)
//   profile 1 (round): e = (1 - c^2)^2 with c = 1 - e (soft crease); profile 0
//   (v) is unchanged
//   e *= 1 - breakup * smoothstep(0.4, 0.7, n1(hash, (x + hl) / breakup_len))
//   value = depth * env * e;  output = max over hairlines.
// rough (k = 2 x rough): the line wanders by up to 0.3 k of width / 2, the pressure changes along it (depth and
// width), the groove leans to one side, its sides are torn (one noise per texel) and a wide one has drag lines
// on its floor (profile v; a round fold keeps soft sides and a smooth floor).
// density (optional): one keep-or-drop per stroke, u01(hash2(seed_hash, stroke, 7)) <
// density at the stroke centre (bilinear, wrapped), as scatter does.

// #include "lib/fractal.wgsl"

const SC_REACH: f32 = 0.9;       // most half widths, times k, that rough moves the groove's side outwards

// Smooth random value 0..1 along a hairline, one stream per use.
fn sc_along(hb: u32, x: f32, stream: u32) -> f32 {
    let f = floor(x);
    let t = x - f;
    let k = u32(max(f, 0.0));
    let a = u01(hash2(hb, k, stream));
    let b = u01(hash2(hb, k + 1u, stream));
    return a + (b - a) * (t * t * (3.0 - 2.0 * t));
}

fn centre_read(t: texture_2d<f32>, c: vec2<f32>) -> f32 {
    let n = vec2<i32>(textureDimensions(t));
    let q = c - 0.5;
    let f = floor(q);
    let w = q - f;
    let p = vec2<i32>(f);
    let a = load_wrapped(t, p, n).r;
    let b = load_wrapped(t, p + vec2<i32>(1, 0), n).r;
    let e = load_wrapped(t, p + vec2<i32>(0, 1), n).r;
    let g = load_wrapped(t, p + vec2<i32>(1, 1), n).r;
    let top = a + (b - a) * w.x;
    let bot = e + (g - e) * w.x;
    return top + (bot - top) * w.y;
}

fn hairline(px: f32, py: f32, hl: f32, hw: f32, depth: f32, bend: f32, hb: u32, fine: f32) -> f32 {
    let t = px / hl;
    if (!(t >= -1.0 && t <= 1.0)) {
        return 0.0;
    }
    let tt = t * t;
    var yb = py - bend * (1.0 - tt);
    let k = 2.0 * params.rough;
    if (k > 0.0 && abs(yb) > hw * (1.0 + SC_REACH * k) + params.wander) {
        return 0.0;
    }
    let u = (t + 1.0) * 0.5;
    let env = 1.0 - tt + ((1.0 - u * u) - (1.0 - tt)) * params.taper;
    var width = hw * sqrt(max(env, 0.0));
    let x = (px + hl) / params.bend_len;      // a tool moves on: nothing bends within a few widths
    var press = 1.0;
    if (k > 0.0) {
        yb = yb - params.wander * ((sc_along(hb, x, 21u) - 0.5) + 0.2 * (sc_along(hb, x * 2.7, 22u) - 0.5));
        press = sc_along(hb, x * 0.7, 23u);
        var torn = 0.7 * fine;
        if (params.profile == 1u) { torn = 0.2 * fine; }                 // a fold has no torn sides and no drag lines
        width = width * max(1.0 + 0.2 * min(k, 1.0) + k * (0.4 * (press - 0.5) + torn), 0.2);
    }
    if (!(width > 0.0)) {
        return 0.0;
    }
    var e = clamp(1.0 - abs(yb) / max(width, 1e-30), 0.0, 1.0);
    if (k > 0.0) {
        let m = min(k, 1.0);
        let lean = (0.9 * m) * (u01(hash2(hb, 1u, 24u)) - 0.5);
        let c = yb / max(width, 1e-30) + lean / 3.0;            // its weight stays on the line
        e = clamp(min((1.0 + c) / (1.0 + lean), (1.0 - c) / (1.0 - lean)), 0.0, 1.0);
        let wide = m * clamp(0.5 * hw - 1.0, 0.0, 1.0);
        if (wide > 0.0 && params.profile == 0u) {
            e = min(e * (1.0 + (0.5 * wide) * (0.5 - sc_along(hb, 4.0 * (clamp(c, -1.0, 1.0) + 1.0) + 1.5 * sc_along(hb, x * 0.5, 26u), 25u))), 1.0);
        }
        e = e * (1.0 - (0.4 * m) * (1.0 - press));
    }
    if (params.profile == 1u) {
        // round: (1 - c^2)^2 with c = |y'| / width, a soft crease with smooth shoulders
        let c = 1.0 - e;
        e = (1.0 - c * c) * (1.0 - c * c);
        if (!(c < 1.0)) {
            e = 0.0;
        }
    }
    if (params.breakup > 0.0) {
        let sx = (px + hl) / params.breakup_len;
        let f = floor(sx);
        let fr = sx - f;
        let k0 = u32(max(f, 0.0));
        let a = u01(hash2(hb, k0, 9u));
        let b = u01(hash2(hb, k0 + 1u, 9u));
        let nz = a + (b - a) * fr;
        let s = clamp((nz - 0.4) / (0.7 - 0.4), 0.0, 1.0);
        e = e * (1.0 - params.breakup * (s * s * (3.0 - 2.0 * s)));
    }
    return depth * env * e;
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
    let ibase = u32(G * G);
    let rbase = u32(params.rec_base);
    let px = f32(gid.x) + 0.5;
    let py = f32(gid.y) + 0.5;
    var best = 0.0;
    var fine = 0.0;
    if (params.rough > 0.0 && cnt > 0u) {
        fine = fr_noise(hash_seed(params.seed_hash, 61u), texel_uv(gid.xy, ctx.size), params.edge_f, 6, 0.7, W);
    }
    for (var e = 0u; e < cnt; e = e + 1u) {
        let j = start + e;
        let k = u32(table[ibase + j / 4u][j % 4u]);
        let r = rbase + 3u * k;
        let a = table[r];
        let b = table[r + 1u];
        let c = table[r + 2u];
        if (params.has_density == 1u) {
            if (!(u01(hash2(params.seed_hash, u32(c.w), 7u)) < centre_read(density, c.xy))) {
                continue;
            }
        }
        var dx = px - a.x;
        var dy = py - a.y;
        dx = dx - W * floor(dx / W + 0.5);
        dy = dy - H * floor(dy / H + 0.5);
        let qx = a.z * dx + a.w * dy;
        let qy = -a.w * dx + a.z * dy;
        let v = hairline(qx, qy, b.x, b.y, b.z, b.w, u32(c.z), fine);
        best = max(best, v);
    }
    textureStore(out_out, vec2<i32>(gid.xy), gray4(best));
}
