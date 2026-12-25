// fine_detail: what a surface shows from close up, equally strong at every size down to the texel.
// Mirror and full description: patina/tex/reference/fine_detail.py. size arrives in texels.
// #include "lib/detail.wgsl"

const TONE: f32 = 0.20;
const PATCH_SPREAD: f32 = 0.099;    // of the noise the patches are made of
const GRAIN_COVER: f32 = 0.112;     // mean of the mask of dt_holes at share 1

// Mask of single grains; cells finer than a texel: a texel shows the mean of several, so its part of one is that much smaller.
fn grains(key: u32, uv: vec2<f32>, n: i32, share: f32, W: f32) -> f32 {
    let single = min(W / f32(n), 1.0);
    return single * dt_holes(key, uv, n, share, W).y + (1.0 - single) * GRAIN_COVER * clamp(share, 0.0, 1.0);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    var key = hash_seed(ctx.seed, params.seed);
    let place = fr_noise(hash_seed(key, 31u), uv, 3, 8, 0.62, W) / PATCH_SPREAD;
    let t = 1.2 * params.patchy;
    let gather = min(exp(t * place - 0.5 * t * t), 4.0);                                       // mean 1
    let lively = 1.0 + params.patchy * (clamp(0.4 + 0.6 * gather, 0.0, 1.8) - 1.0);
    var k = vec3<f32>(1.0);                                     // how strong tone, tint and grains are on this piece
    if (params.has_id == 1u) {
        key = hash_seed(hash_seed(key, 9u), textureLoad(id, p, 0).r);
        let u = vec3<f32>(u01(hash2(key, 21u, 77u)), u01(hash2(key, 22u, 77u)), u01(hash2(key, 23u, 77u)));
        k = 1.0 + params.vary * (0.25 + 2.25 * u * u - 1.0);
    }
    let size = params.size / W;
    let f = i32(floor(1.0 / size + 0.5));
    let q = params.specks * k.z;
    let tone = dt_pink(hash_seed(key, 1u), uv, f, W);
    let tint = dt_pink(hash_seed(key, 2u), uv, f, W);
    let many = clamp(1.0 + 2.5 * fr_noise(hash_seed(key, 3u), uv, f, 3, 0.6, W), 0.0, 2.0) * gather;
    let g1 = grains(hash_seed(key, 4u), uv, min(f * 24, 8192), 0.10 * q * many, W);
    let g2 = grains(hash_seed(key, 5u), uv, min(f * 60, 8192), 0.25 * q * many, W);
    let k1 = grains(hash_seed(key, 6u), uv, min(f * 32, 8192), 0.12 * q * many, W);
    let d1 = dt_holes(hash_seed(key, 7u), uv, f * 4, 0.45 * params.pits * k.z * many, W);
    let d2 = dt_holes(hash_seed(key, 8u), uv, f * 14, 0.8 * params.pits * k.z * many, W);
    let crack = dt_hairline(hash_seed(key, 10u), uv, max(i32(floor(0.4 * f32(f) + 0.5)), 1), params.cracks,
                            0.02 * size * W, W);
    var b1 = vec2<f32>(0.0);
    var b2 = vec2<f32>(0.0);
    if (params.bumps > 0.0) {
        b1 = dt_bumps(hash_seed(key, 12u), uv, f * 4, 0.5 * params.bumps * k.z * many, W);
        b2 = dt_bumps(hash_seed(key, 13u), uv, f * 10, 0.6 * params.bumps * k.z * many, W);
    }
    let speck = max(g1, g2);
    let height = 0.75 + 0.7 * fr_noise(hash_seed(key, 11u), uv, f, 13, 0.57, W) - 1.2 * d1.x - 0.35 * d2.x - 0.30 * crack;
    textureStore(out_tone, p, gray4(clamp(0.5 + TONE * k.x * lively * tone + 0.30 * speck - 0.22 * k1, 0.0, 1.0)));
    textureStore(out_tint, p, gray4(clamp(0.5 + TONE * k.y * tint, 0.0, 1.0)));
    textureStore(out_height, p, gray4(clamp(height + 0.03 * speck + 0.8 * b1.x + 0.32 * b2.x, 0.0, 1.0)));
    textureStore(out_specks, p, gray4(speck));
    textureStore(out_pits, p, gray4(max(d1.y, d2.y)));
    textureStore(out_cracks, p, gray4(crack));
    textureStore(out_bumps, p, gray4(max(b1.y, b2.y)));
}
