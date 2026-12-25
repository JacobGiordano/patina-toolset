// masonry, last pass (bed): the mortar over the units; only the two heights decide which one shows.
// Mirror and full description: patina/tex/reference/masonry.py. All heights in c.
// #include "lib/detail.wgsl"

const BANK: f32 = 0.15;

fn draw(key: u32, k: u32) -> f32 {
    return u01(hash2(key, k, 77u));
}

fn level01(h: f32) -> vec4<f32> {
    return gray4(clamp(0.8 + 0.2 * h, 0.0, 1.0));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ctx.size.x || gid.y >= ctx.size.y) { return; }
    let p = vec2<i32>(gid.xy);
    let uv = texel_uv(gid.xy, ctx.size);
    let W = f32(ctx.size.x);
    let f = params.f;
    let s = hash_seed(ctx.seed, params.seed);
    let km = hash_seed(s, 6u);
    let key = hash_seed(hash_seed(s, 5u), textureLoad(id, p, 0).r);
    let g = textureLoad(geo, p, 0);
    let unit = textureLoad(face, p, 0);
    let e = g.g;
    let hu = unit.b;
    let a = textureLoad(wide, p, 0);                            // the wall round about: a unit that lies back is below it
    let b = textureLoad(tight, p, 0);
    let far = a.r / max(a.g, 0.05);
    let near = (b.r + 0.02 * far) / (b.g + 0.02);               // the units right beside it: from a high one the mortar runs down to a low one
    let inside = max(e, 0.0);
    let drift = fr_noise(hash_seed(km, 1u), uv, 5, 4, 0.55, W);
    let lump = fr_noise(hash_seed(km, 2u), uv, f * 3, 4, 0.65, W);
    // where the trowel dragged mortar over the faces, and its marks along the stroke
    let swipe = fr_noise2(hash_seed(km, 3u), uv, vec2<i32>(max(f * 3 / 8, 2), max(f * 5 / 8, 3)), 4, 0.6, W);
    let rub = fr_noise2(hash_seed(km, 4u), uv, vec2<i32>(max(f * 3 / 2, 2), min(f * 5, 256)), 3, 0.7, W);
    let sand = fr_noise(hash_seed(km, 5u), uv, f * 4, 9, 0.62, W);
    let speck = fr_noise(hash_seed(km, 6u), uv, f * 40, 4, 0.7, W);
    let fine = fr_noise(hash_seed(km, 20u), uv, f * 18, 5, 0.72, W);               // the sand itself: everywhere, also on trowelled mortar
    let grit = fr_smooth(0.18, 0.34, fr_noise(hash_seed(km, 7u), uv, min(f * 13, 256), 1, 0.5, W));
    // seen from the side the mortar is a U: level with each unit where it meets it, lowest in the middle of the joint
    let sunk = 1.0 - fr_smooth(-max(params.half_gap, 0.35), 0.32, e);
    // a trowel that slipped: thick smears over a few units, more of them the fuller the joints
    let smear = max(swipe - 0.66 * (1.0 - params.mortar), 0.0);
    let level = 1.2 * (params.mortar - 0.70) + 0.45 * max(far - near, 0.0);
    let depth = (0.03 + 0.38 * (1.0 - params.mortar)) * clamp(1.0 + 2.2 * fr_noise(hash_seed(km, 8u), uv, f * 2, 3, 0.6, W), 0.2, 2.2);
    // trowelled skin, and patches where it weathered off to the sand and stones inside; laps where one stroke ends on another;
    // stretches of joint eaten out deep; lumps that fell out
    let eaten = fr_smooth(-0.02, 0.035, fr_noise(hash_seed(km, 12u), uv, max(f, 3), 8, 0.62, W) + 0.5 * params.wear - 0.225) * min(8.0 * params.wear, 1.0);
    let laps = fr_smooth(0.0, 0.02, fr_noise2(hash_seed(km, 13u), uv, vec2<i32>(max(f / 2, 2), max(f, 3)), 7, 0.55, W) - 0.03);
    let raked = fr_smooth(0.18, 0.40, fr_noise2(hash_seed(km, 14u), uv, vec2<i32>(max(f * 3 / 4, 2), max(f * 3 / 2, 3)), 5, 0.6, W)
                          + 0.12 * params.wear);
    let fell = dt_holes(hash_seed(km, 15u), uv, max(f * 3, 4), 0.02 + 0.10 * params.wear, W).x;
    let stones = dt_bumps(hash_seed(km, 16u), uv, f * 28, 0.05 + 0.25 * eaten, W).x;
    // sand grains packed side by side: round tops, dark creases between them
    let grain = abs(fr_noise(hash_seed(km, 18u), uv, f * 14, 6, 0.62, W));
    var bed = near + level - sunk * (depth + 0.45 * raked) + 0.15 * drift + 1.6 * smear + 0.10 * laps - 0.12 * eaten
              - 0.9 * fell + 0.40 * stones + 0.30 * (0.5 + eaten) * grain + 0.14 * lump
              - (0.12 * inside + 0.32 * min(inside, 0.6)) * (1.0 - 0.8 * fr_smooth(0.0, 0.10, smear))
              + 0.45 * (0.30 + 0.80 * eaten) * sand + 0.30 * fine + 0.05 * speck + 0.05 * grit + 0.05 * rub * (1.0 - eaten);
    // in stretches the mortar crumbled away beside the unit, which stands out as a ledge there; where most of it went, a
    // narrow ragged gap with real depth. None under a smear
    // It goes mostly under a unit, where the wet gets in, and seldom above one: up = 1 below the unit, 0 above it
    let n = vec2<i32>(ctx.size);
    let r = max(i32(round(0.35 * params.c)), 1);
    let up = clamp(0.22 + 2.4 * (load_wrapped(tight, p - vec2<i32>(0, r), n).g - load_wrapped(tight, p + vec2<i32>(0, r), n).g), 0.03, 1.0);
    let split = up * fr_smooth(0.0, 0.30, fr_noise(hash_seed(key, 62u), uv, f * 4, 3, 0.45, W) + 0.35 * params.wear - 0.29 + 0.24 * (draw(key, 34u) - 0.5))
                * min(4.0 * params.wear, 1.0) * select(1.0, 0.4, params.style == 1u) * (1.0 - fr_smooth(0.0, 0.10, smear));
    let gone = draw(key, 35u);
    bed = bed - split * 0.22 * fr_smooth(-0.90, -0.05, e)
          - split * (0.25 + 1.1 * gone * gone) * (1.0 - fr_smooth(0.5, 1.0, -(e + 0.22 * sand + 0.55 * lump) / ((0.03 + 0.55 * split) * clamp(1.25 + 5.0 * fr_noise(hash_seed(key, 63u), uv, f * 9, 2, 0.6, W), 0.1, 3.0))));
    // on a face the mortar is a thin smear that follows it, so a buried unit still shows its outline; thick only near
    // the joint and where the trowel left a lump
    let lim = 0.14 + 0.9 * fr_smooth(0.26, 0.42, swipe);
    let full = bed - hu;                                        // how thick the mortar lies on the unit
    let lap = select(full, mix(full, lim * (1.0 - exp(-max(full, 0.0) / lim)), fr_smooth(0.0, 2.5, e)), full > 0.0);
    bed = hu + lap;
    let q = max(BANK - abs(lap), 0.0) / BANK;
    let thick = max(lap, 0.0) + q * q * BANK * 0.25;            // it banks up where the two meet
    // a trowelled edge is crisp in some places, and in others the mortar thins out to a grey film
    let feather = select(0.15, 0.5, params.style == 1u) * fr_smooth(-0.05, 0.25, fr_noise(hash_seed(km, 19u), uv, f * 2, 3, 0.55, W));
    let cover = fr_smooth(-0.13 - 0.3 * feather, -0.08 + feather, lap + select(0.08, 0.20, params.style == 1u) * fr_noise(hash_seed(km, 11u), uv, f * select(20, 6, params.style == 1u), select(5, 8, params.style == 1u), 0.72, W)
                          + 0.40 * min(inside, 1.0) * fr_noise(hash_seed(km, 17u), uv, f * 2, 5, 0.6, W));     // a thin skin tears
    // dirt and lime: a rim round every face, wide on some units, patches with a clear border, and a few units under it all
    let rim = exp(-inside * (0.5 + 2.0 * draw(key, 16u)));
    let dirty = draw(key, 15u) * draw(key, 15u);
    let stain = fr_noise(hash_seed(km, 9u), uv, max(f, 4), 8, 0.66, W) + 0.9 * max(swipe - 0.05, 0.0);     // and where the trowel wiped
    let film = max(fr_smooth(0.14, 0.50, 0.60 * rim + 0.8 * stain + 0.60 * dirty),
                   0.85 * fr_smooth(0.0, 0.05, fr_noise(hash_seed(key, 33u), uv, f * 3, 8, 0.66, W) + 0.5 * stain - 0.09 + 0.20 * dirty));
    let lost = clamp((g.r - hu) * 2.0, 0.0, 1.0) * unit.g;
    let mott = fr_noise(hash_seed(key, 3u), uv, f, 5, 0.6, W);
    let tone = clamp(0.5 + 0.5 * (draw(key, 13u) - 0.5) + 0.15 * fr_noise(hash_seed(km, 10u), uv, 4, 3, 0.6, W) + 1.1 * mott
                     + 0.5 * fr_noise(hash_seed(key, 4u), uv, f * 10, 3, 0.8, W) - 0.55 * max(-unit.a, 0.0), 0.0, 1.0);
    textureStore(out_height, p, level01(hu + thick));
    textureStore(out_units, p, level01(hu));
    textureStore(out_mortar, p, level01(bed));
    textureStore(out_gap, p, gray4(cover));
    textureStore(out_damage, p, gray4(max(g.a, lost) * (1.0 - cover) + eaten * cover));
    textureStore(out_pits, p, gray4(max(unit.a, 0.0) * unit.g * (1.0 - cover)));
    textureStore(out_film, p, gray4(film));
    textureStore(out_tone, p, gray4(tone));
}
