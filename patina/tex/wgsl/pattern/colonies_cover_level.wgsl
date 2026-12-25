// colonies cover: one invocation reads the summed histogram and writes the outline level t0 so
// that cover x the density sum (the texel count without density) of G lies above it, linear
// inside its bin, clamped to [0.02, 1.5]. Mirror: cover_level() in patina/tex/reference/colonies.py.

fn cl_bin(b: u32) -> f32 {
    return f32(textureLoad(hist, vec2<i32>(i32(b % 16u), i32(b / 16u)), 0).r);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    var total = 0.0;
    for (var b = 0u; b < 254u; b++) {
        total = total + cl_bin(b);
    }
    let dsum = cl_bin(254u) * (1.0 / 64.0);
    let goal = total - params.cover * dsum;
    var cum = 0.0;
    var t = 1.5;
    for (var b = 0u; b < 254u; b++) {
        let c = cl_bin(b);
        if (c > 0.0 && cum + c >= goal) {
            let frac = clamp((goal - cum) / c, 0.0, 1.0);
            t = -0.5 + (f32(b) + frac) / 127.0;
            break;
        }
        cum = cum + c;
    }
    textureStore(out_dst, vec2<i32>(0, 0), gray4(clamp(t, 0.02, 1.5)));
}
