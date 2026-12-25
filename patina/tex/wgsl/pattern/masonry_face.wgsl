// masonry, pass 3 (face): pits, pinholes and grain on the worn units. dst: r = height * on the unit, g = on the unit,
// b = height in c, a = holes and cracks, or below 0: burnt blisters. Mirror: patina/tex/reference/masonry.py.
// #include "lib/detail.wgsl"

const CRACK: f32 = 0.045;     // width of a hairline crack, c

fn draw(key: u32, k: u32) -> f32 {
    return u01(hash2(key, k, 77u));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let f = params.f;
    let key = hash_seed(hash_seed(hash_seed(ctx.seed, params.seed), 5u), textureLoad(id, p, 0).r);
    let dense = draw(key, 14u) * draw(key, 14u);
    let mott = fr_noise(hash_seed(key, 3u), uv, f, 5, 0.6, W);
    let wear = params.wear;
    let e = textureLoad(geo, p, 0).g;
    let along = fr_smooth(-0.10, 0.25, fr_noise(hash_seed(key, 42u), uv, f * 2, 2, 0.55, W));
    let many = clamp((0.25 + 0.45 * wear) * dense + 0.5 * max(mott, 0.0), 0.0, 1.0);
    // every size of grain down to the texel; the rim is crumbly
    let rough = clamp(0.30 + 1.25 * dense + 1.5 * mott, 0.2, 1.6) * (0.55 + 0.95 * textureLoad(geo, p, 0).a) + 1.5 * 1.65 * wear * along * exp(-max(e, 0.0) * 2.5);
    let d1 = dt_holes(hash_seed(key, 20u), uv, f * 12, 0.13 * many, W);
    let d2 = dt_holes(hash_seed(key, 21u), uv, f * 45, 0.35 * many, W);
    let crack = dt_hairline(hash_seed(key, 22u), uv, f, (0.25 + 0.75 * wear) * draw(key, 21u) * draw(key, 21u), CRACK * params.c, W);
    // no two units have the same surface: some are pocked all over, some torn, some show drag lines, some are nearly smooth
    // blisters burnt dark in the kiln and round pits, in clusters
    let part = fr_smooth(-0.06, 0.14, fr_noise(hash_seed(key, 52u), uv, f * 3, 4, 0.55, W) + 0.24 * (draw(key, 27u) - 0.5));
    let spotted = select(1.0, 0.25, params.style == 1u) * (0.06 + 0.94 * draw(key, 26u) * draw(key, 26u)) * part;
    let pocked = fr_smooth(0.70, 0.90, draw(key, 33u)) * part;
    let torn = fr_smooth(0.62, 0.95, draw(key, 28u)) * part;
    let dragged = select(fr_smooth(0.60, 0.90, draw(key, 29u)), 0.0, params.style == 1u);
    let plain = 1.0 - 0.65 * fr_smooth(0.65, 0.75, draw(key, 30u));
    let d3 = dt_holes(hash_seed(key, 23u), uv, f * 13, 0.70 * pocked, W);
    let d4 = dt_bumps(hash_seed(key, 24u), uv, f * 11, 0.85 * spotted, W);
    let d5 = dt_bumps(hash_seed(key, 25u), uv, f * 28, 0.75 * spotted, W);
    let d6 = dt_holes(hash_seed(key, 26u), uv, f * 5, 0.30 * 1.65 * wear * draw(key, 32u), W);     // shallow dents
    let h = textureLoad(worn, p, 0).r - 6.5 * (d1.x * d1.y / 12.0 + d2.x / 45.0) - 0.12 * crack - 0.60 * d3.x * d3.y
            + 0.60 * d4.x + 0.28 * d5.x - 0.35 * d6.x * d6.y * d6.y * (3.0 - 2.0 * d6.y)
            + 0.12 * rough * plain * fr_noise(hash_seed(key, 30u), uv, f * 22, 7, 0.68, W)
            + 0.75 * torn * abs(fr_noise(hash_seed(key, 31u), uv, f * 6, 7, 0.62, W))
            + 0.07 * dragged * fr_noise2(hash_seed(key, 32u), uv, vec2<i32>(max(f / 2, 1), f * 12), 4, 0.7, W);
    let on = select(0.0, 1.0, e > 0.0);
    let holed = max(max(d1.y, d2.y), max(d3.y, crack));
    let burnt = max(d4.y, d5.y);
    textureStore(out_dst, p, vec4<f32>(h * on, on, h, select(holed, -burnt, burnt > holed)));
}
