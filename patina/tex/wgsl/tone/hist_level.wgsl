// hist_level: one invocation reads the final 256-bin histogram (16 x 16) and (min, max), and writes
// (quantile p_lo, quantile p_hi, min, max) to the 1 x 1 dst. A quantile interpolates linearly
// inside its bin. Mirror: quantile() in patina/tex/reference/histogram.py (same float32 steps).

fn quantile(q: f32, total: f32, lo: f32, w: f32) -> f32 {
    let goal = q * total;
    var cum = 0.0;
    var last = 0u;
    for (var b = 0u; b < 256u; b++) {
        let c = f32(textureLoad(hist, vec2<i32>(i32(b % 16u), i32(b / 16u)), 0).r);
        if (c > 0.0) {
            if (cum + c >= goal) {
                let frac = clamp((goal - cum) / c, 0.0, 1.0);
                return lo + (f32(b) + frac) * w;
            }
            last = b;
        }
        cum = cum + c;
    }
    return lo + f32(last + 1u) * w;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let m = textureLoad(mm, vec2<i32>(0, 0), 0);
    var total = 0.0;
    for (var b = 0u; b < 256u; b++) {
        total = total + f32(textureLoad(hist, vec2<i32>(i32(b % 16u), i32(b / 16u)), 0).r);
    }
    let w = (m.y - m.x) / 256.0;
    textureStore(out_dst, vec2<i32>(0, 0),
                 vec4<f32>(quantile(params.p_lo, total, m.x, w), quantile(params.p_hi, total, m.x, w), m.x, m.y));
}
