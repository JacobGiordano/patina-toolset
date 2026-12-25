// smear: one-sided smear along a fixed direction (a sibling of slope_march.wgsl).
// Each texel looks upstream, against d = (cos angle, sin angle), over L texels
// (L = length, times length_by at this texel when bound, clamped to 0..1): n + 1
// samples at s = k / n, k = 0..n (n = clamp(ceil(length), 1, 256), fixed per node),
// read bilinearly at p - d * (k * L / n), weighted w(s) = (1 - s)^falloff (1 when
// falloff is 0). mode 0 max: max(x * w); mode 1 average: sum(x * w) / sum(w).
// Marks keep their own value (s = 0 has weight 1) and gain a tail pointing along d.
// length_at 1 (mark, the default with length_by bound): every sample k at distance t = k * length / n
// upstream reads length_by there too, Lm = length * length_by(sample), and weighs
// (1 - t / Lm)^falloff when t < Lm, else 0: each mark's tail has its own length and still fades
// to 0 at its end. length_at 0 (tail): L is scaled by length_by at this texel (above).
// Mirror: patina/tex/reference/smear.py.

fn smear_weight(s: f32) -> f32 {
    if (params.falloff == 0.0) {
        return 1.0;
    }
    let b = 1.0 - s;
    if (b <= 0.0) {
        return 0.0;
    }
    return pow(b, params.falloff);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let n = vec2<i32>(ctx.size);
    let p = vec2<i32>(gid.xy);
    let steps = clamp(i32(ceil(params.length)), 1, 256);
    let a = params.angle * 0.017453292;
    let d = vec2<f32>(cos(a), sin(a));
    if (params.has_length_by == 1u && params.length_at == 1u) {
        let st = params.length / f32(steps);
        var am = fetch_x(p);
        var ws = 1.0;
        for (var k = 1; k <= steps; k++) {
            let t = f32(k) * st;
            let o = d * (-t);
            let lm = params.length * clamp(sample_off_p2(length_by, p, o, n).r, 0.0, 1.0);
            var w = 0.0;
            if (t < lm) {
                w = smear_weight(t / lm);
            }
            let v = sample_off_p2(x, p, o, n);
            if (params.mode == 0u) {
                am = max(am, v * w);
            } else {
                am = am + v * w;
                ws = ws + w;
            }
        }
        if (params.mode == 1u) {
            am = am / ws;
        }
        store_out(p, am);
        return;
    }
    var L = params.length;
    if (params.has_length_by == 1u) {
        L = L * clamp(textureLoad(length_by, p, 0).r, 0.0, 1.0);
    }
    let stp = L / f32(steps);
    var acc = fetch_x(p);
    var wsum = 1.0;
    for (var k = 1; k <= steps; k++) {
        let s = f32(k) / f32(steps);
        let w = smear_weight(s);
        // n is the render size, a power of two: the mask wrap
        let v = sample_off_p2(x, p, d * (-(f32(k) * stp)), n);
        if (params.mode == 0u) {
            acc = max(acc, v * w);
        } else {
            acc = acc + v * w;
            wsum = wsum + w;
        }
    }
    if (params.mode == 1u) {
        acc = acc / wsum;
    }
    store_out(p, acc);
}
