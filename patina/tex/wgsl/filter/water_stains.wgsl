// water_stains, main pass: runs of every width, dark at their source, that end raggedly and break up into grain. Mirror and full
// description: patina/tex/reference/water_stains.py.
// #include "lib/water.wgsl"

// The number that a normal variable stays below with probability p.
fn probit(p: f32) -> f32 {
    return 4.91 * (pow(p, 0.14) - pow(1.0 - p, 0.14));
}

// Noise around 0 with a standard deviation of about 1: one octave of streaks, n.x cells across and n.y down.
fn streak(key: u32, uv: vec2<f32>, n: vec2<i32>, W: f32) -> f32 {
    return 4.7 * fr_noise2(key, uv, n, 1, 1.0, W);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let n = vec2<i32>(ctx.size);
    let W = f32(n.x);
    let uv = texel_uv(gid.xy, ctx.size);
    let f = params.f;                                  // cells per tile: the broadest runs,
    let ly = params.ly;                                // how often a run changes on its way down,
    let g = params.g;                                  // and the largest specks
    let s = hash_seed(ctx.seed, params.seed);
    let gr = 2.0 * params.grain;

    let mid = 8.7 * fr_noise(hash_seed(s, 11u), uv, max(g / 7, 2), 5, 0.6, W);
    let fine = 9.0 * fr_noise(hash_seed(s, 12u), uv, g, 4, 0.75, W);
    let pix = 2.7 * dt_pink(hash_seed(s, 13u), uv, g * 5, W);
    let spots = 9.0 * fr_noise(hash_seed(s, 14u), uv, max(g / 2, 2), 4, 0.6, W);
    let flecks = 7.2 * fr_noise(hash_seed(s, 15u), uv, g * 2, 3, 0.5, W);
    let cloud = 7.2 * fr_noise(hash_seed(s, 16u), uv, max(f / 3, 2), 3, 0.5, W);

    // the runs wander, their sides are frayed, and each ends at a height of its own
    let side = params.wander * 0.13 * params.width * streak(hash_seed(s, 21u), uv, vec2<i32>(max(f / 2, 2), ly * 3), W) + 0.03 * gr * params.speck * fine;
    let x = uv.x + side / W;
    let at = vec2<f32>(x, uv.y);
    let col = wt_column(s, x, f, params.uneven, W);
    var wet = 1.0 - (f32(p.y) + 0.5) / (params.length * col.x);                // 1 at the top edge, 0 at the end of the run
    if (params.has_source == 1u) { wet = sample_off(fall, p, vec2<f32>(side, 0.0), n).r; }
    let jag = params.uneven * (0.14 * streak(hash_seed(s, 22u), uv, vec2<i32>(f * 4, ly), W) + 0.07 * streak(hash_seed(s, 23u), uv, vec2<i32>(f * 13, ly * 2), W)) + 0.02 * gr * mid;
    wet = clamp(wet + jag * clamp(1.0 - wet, 0.0, 1.0), 0.0, 1.0);
    var want = params.strength * wet;
    if (params.has_amount == 1u) {                     // a coarse table will do: it is smoothed along the run, and no two columns read it at the same height
        want = 0.0;
        for (var i = -3; i <= 3; i++) { want = want + sample_off(amount, p, vec2<f32>(side, params.length * (0.4 * jag + 0.045 * f32(i))), n).r * f32(4 - abs(i)) / 16.0; }
    }
    want = clamp(want, 0.0, 1.0);

    let st = 0.40 * streak(hash_seed(s, 31u), at, vec2<i32>(f * 20, ly * 2), W) + 0.45 * streak(hash_seed(s, 32u), at, vec2<i32>(f * 7, ly), W)
           + 0.38 * streak(hash_seed(s, 33u), at, vec2<i32>(f * 5 / 2, ly), W) + 0.30 * streak(hash_seed(s, 34u), at, vec2<i32>(f, ly), W);
    let runs = params.streaky * 2.0 * (st + 2.2 * params.uneven * col.y);
    var dirt = 0.0;
    if (params.has_surface == 1u) { dirt = 4.0 * (0.5 - textureLoad(surface, p, 0).r); }
    let q = probit(want);
    // a soft film, and what grows and settles in it: specks and pores first, bare flecks between
    let a = runs + 0.42 * cloud + gr * (0.40 * mid + 0.20 * fine + 0.16 * pix) + 0.5 * dirt;
    let b = runs + 0.42 * cloud + gr * (0.42 * mid + 0.62 * fine + 0.50 * pix + 0.55 * spots - 1.5 * fr_smooth(1.2, 2.4, spots) + 1.6 * fr_smooth(1.3, 2.4, flecks)) + dirt;
    let film = fr_smooth(-4.5, 4.9, a + 0.2 + params.spread.x * q);
    let growth = fr_smooth(-3.0, 3.3, b + 0.15 + params.spread.y * q);
    textureStore(out_out, p, gray4(mix(film, growth, 0.4)));
    textureStore(out_growth, p, gray4(growth));
    textureStore(out_wet, p, gray4(wet));
}
